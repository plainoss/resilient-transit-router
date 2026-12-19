use crate::delay_model::{DelayDist, DelayModel, NUM_BINS};
use crate::gtfs::{Connection, DayTimetable, Trip};
use crate::montecarlo::{
    credited_live_dep_delay, current_rtrp_context, rescore_itinerary_with_rtrp_and_feed_ts,
    McMetrics,
};
use crate::realtime::{
    analytical_dep_catch_prob, rtrp_live_shift_min, LiveDepForecast, LiveOverlay, DOOR_HAIRCUT_MIN,
};
use crate::rtrp::RtrpSnapshot;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TicketMode {
    Flex,
    Regional,
    Sparpreis,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RiskProfile {
    Balanced,
    Mean,
    P90,
}

impl RiskProfile {
    pub fn default_theta(self) -> f64 {
        match self {
            RiskProfile::Mean => 0.0,
            RiskProfile::Balanced => 0.025,
            RiskProfile::P90 => 0.075,
        }
    }

    pub fn default_miss_penalty(self) -> f64 {
        match self {
            RiskProfile::Mean => 0.0,
            RiskProfile::Balanced => 10.0,
            RiskProfile::P90 => 20.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WalkPace {
    Fast,
    #[default]
    Normal,
    Relaxed3,
    Relaxed5,
}

impl WalkPace {
    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "fast" | "experienced" | "sprint" => Some(Self::Fast),
            "normal" | "standard" => Some(Self::Normal),
            "relaxed3" | "relaxed_3" | "relaxed+3" | "relaxed" => Some(Self::Relaxed3),
            "relaxed5" | "relaxed_5" | "relaxed+5" => Some(Self::Relaxed5),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct QueryParams {
    pub origin_idx: u32,
    pub dest_idx: u32,
    pub origin_nodes: Vec<u32>,
    pub dest_nodes: Vec<u32>,
    pub origin_label: Option<String>,
    pub dest_label: Option<String>,
    pub max_transfers: usize,
    pub mode: TicketMode,
    pub deadline_min: Option<i32>,
    pub risk_profile: RiskProfile,
    pub theta: f64,
    pub miss_penalty_min: f64,
    pub walk_offset_min: i32,
    pub walk_pace: WalkPace,
    pub hub_walks: HashMap<String, i32>,
    pub min_dep_min: i32,
    pub max_dep_min: i32,
}

impl QueryParams {
    pub fn resolved_origin_nodes(&self) -> Vec<u32> {
        if self.origin_nodes.is_empty() {
            vec![self.origin_idx]
        } else {
            self.origin_nodes.clone()
        }
    }

    pub fn resolved_dest_nodes(&self) -> Vec<u32> {
        if self.dest_nodes.is_empty() {
            vec![self.dest_idx]
        } else {
            self.dest_nodes.clone()
        }
    }
}

/// Compute DB Navigator parity metadata (terminus headsign, intermediate/total stops, and hub tracks) for a leg.
fn leg_db_parity_meta(
    tt: &DayTimetable,
    trip: &crate::gtfs::Trip,
    board_pos: usize,
    alight_pos: usize,
) -> (String, usize, usize, Option<String>, Option<String>) {
    let terminus_name = trip
        .stop_indices
        .last()
        .and_then(|&si| tt.stations.get(si as usize))
        .map(|s| s.name.clone())
        .unwrap_or_default();
    let intermediate_stops_count = alight_pos.saturating_sub(board_pos).saturating_sub(1);
    let total_stops = trip.stop_indices.len();
    let dep_track = trip
        .stop_child_ids
        .get(board_pos)
        .and_then(|cid| tt.hub_platforms_cfg.child_platforms.get(cid))
        .map(|p| p.track.clone());
    let arr_track = trip
        .stop_child_ids
        .get(alight_pos)
        .and_then(|cid| tt.hub_platforms_cfg.child_platforms.get(cid))
        .map(|p| p.track.clone());
    (
        terminus_name,
        intermediate_stops_count,
        total_stops,
        dep_track,
        arr_track,
    )
}

#[derive(Debug, Clone, Serialize)]
pub struct LegInfo {
    pub trip_id: String,
    pub raw_trip_id: String,
    pub route_short: String,
    pub train_cat: String,
    pub is_long_distance: bool,
    pub from_id: String,
    pub from_name: String,
    pub to_id: String,
    pub to_name: String,
    pub terminus_name: String,
    pub intermediate_stops_count: usize,
    pub total_stops: usize,
    pub dep_track: Option<String>,
    pub arr_track: Option<String>,
    pub dep_min: i32,
    pub arr_min: i32,
    pub live_delay_min: Option<i32>,
    pub live_dep_delay_min: Option<i32>,
    pub live_dep_sigma_min: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live_upstream_delay_min: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live_upstream_station: Option<String>,
    pub is_ml_forecast: bool,
    pub is_telemetry_missing: bool,
    pub live_canceled: bool,
    pub is_delayed_earlier_catch: bool,
    pub expected_dep_delay_min: f64,
    pub expected_arr_delay_min: f64,
    pub p_delay_gt5: f64,
    pub p_delay_gt15: f64,
    pub p_cancel: f64,
    pub arr_delay_pmf: Vec<f32>,
    pub to_bottleneck_added_delay: f64,
    pub to_station_rho: f64,
    pub is_bottleneck_hub: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct FallbackLeg {
    pub trip_id: String,
    pub from_id: String,
    pub to_id: String,
    pub route_short: String,
    pub from_name: String,
    pub to_name: String,
    pub dep_min: i32,
    pub arr_min: i32,
    pub live_dep_delay_min: Option<i32>,
    pub live_arr_delay_min: Option<i32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FallbackOption {
    pub trigger_label: String,
    pub next_trip_id: String,
    pub next_route_short: String,
    pub next_dep_min: i32,
    pub next_live_dep_delay_min: Option<i32>,
    pub next_eff_dep_min: i32,
    pub wait_added_min: i32,
    pub scheduled_final_arr_min: i32,
    pub expected_final_arr_min: f64,
    pub expected_added_delay_min: f64,
    pub trigger_prob: f64,
    pub joint_prob: f64,
    pub min_trigger_delay_min: i32,
    pub max_trigger_delay_min: i32,
    pub catch_prob: f64,
    pub expected_trigger_arr_min: i32,
    pub missed_route_short: String,
    pub missed_dep_min: i32,
    pub walk_min: i32,
    pub is_delayed_earlier_catch: bool,
    pub is_recovery_fallback: bool,
    pub is_crowded_fallback: bool,
    pub fallback_legs: Vec<FallbackLeg>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TransferNode {
    pub station_id: String,
    pub station_name: String,
    pub from_station_id: String,
    pub from_station_name: String,
    pub to_station_id: String,
    pub to_station_name: String,
    pub from_zone: Option<String>,
    pub to_zone: Option<String>,
    pub hub_name: String,
    pub override_key: String,
    pub scheduled_buffer_min: i32,
    pub effective_buffer_min: i32,
    pub min_transfer_min: i32,
    pub default_walk_min: i32,
    pub floor_walk_min: i32,
    pub walk_min_bound: f64,
    pub walk_max_bound: f64,
    pub is_user_override: bool,
    pub is_cross_zone: bool,
    pub is_delayed_earlier_catch: bool,
    pub recovery_miss_prob: f64,
    pub walk_note: Option<String>,
    pub max_catch_delay_min: i32,
    pub catch_prob: f64,
    pub platform_match_kind: Option<String>,
    pub platform_walk_label: Option<String>,
    pub hold_policy_label: Option<String>,
    pub likely_hold_max_min: Option<i32>,
    pub is_tier1_systemanschluss: bool,
    pub fallbacks: Vec<FallbackOption>,
    #[serde(skip)]
    pub alight_stop_idx: u32,
    #[serde(skip)]
    pub board_stop_idx: u32,
    #[serde(skip)]
    pub alight_coord: (f64, f64),
    #[serde(skip)]
    pub board_coord: (f64, f64),
    #[serde(skip)]
    pub alight_child_id: String,
    #[serde(skip)]
    pub board_child_id: String,
    #[serde(skip)]
    pub next_corridor_dep_gap_min: u16,
    #[serde(skip)]
    pub next_is_long_distance: bool,
    #[serde(skip)]
    pub next_dep_min: i32,
    #[serde(skip)]
    pub p_platform_swap: f64,
    #[serde(skip)]
    pub is_same_platform: bool,
    #[serde(skip)]
    pub is_same_island: bool,
    #[serde(skip)]
    pub hub_station_key: Option<String>,
}

#[derive(Debug, Clone)]
pub struct InternalLegMeta {
    pub trip_idx: u32,
    pub board_leg: u16,
    pub alight_leg: u16,
    pub dep_forecast: Option<LiveDepForecast>,
    pub arr_sigma_min: Option<f64>,
    pub recoverable_dwell_min: f64,
    pub live_arr_is_non_specific_prop: bool,
    pub live_dep_is_non_specific_prop: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResilientItinerary {
    pub id: String,
    pub dep_min: i32,
    pub scheduled_arr_min: i32,
    pub scheduled_duration_min: i32,
    pub scheduled_wait_min: i32,
    pub has_delayed_earlier_catch: bool,
    pub effective_dep_min: i32,
    pub effective_arr_min: i32,
    pub effective_duration_min: i32,
    pub effective_wait_min: i32,
    pub transfers: usize,
    pub legs: Vec<LegInfo>,
    pub transfer_nodes: Vec<TransferNode>,
    pub origin_cancel_fallbacks: Vec<FallbackOption>,
    pub bottleneck_warnings: Vec<String>,
    pub is_canceled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub canceled_reason: Option<String>,
    pub metrics: McMetrics,
    pub score: f64,
    #[serde(skip)]
    pub internal_leg_dists: Vec<DelayDist>,
    #[serde(skip)]
    pub internal_leg_meta: Vec<InternalLegMeta>,
    #[serde(skip)]
    pub internal_dur_samples: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct ProfileEntry {
    pub dep_min: i32,
    pub sched_arr: i32,
    pub expected_arr: f64,
    pub entropic_arr: f64,
    pub sota_prob: f64,
    pub trip_idx: u32,
    pub board_leg: u16,
    pub alight_leg: u16,
    pub rem_rounds: usize,
}

#[derive(Debug, Clone)]
pub struct AlightEntry {
    pub latest_arr: i32,    // = entry.dep_min - disc_walk_min(alight_stop, board_stop)
    pub walk_min: i32,      // effective_walk_min (for MC fallback scaling & FallbackOption.walk_min)
    pub disc_walk_min: i32, // discovery_walk_min (for DP / Stage 3 discovery)
    pub board_stop: u32,
    pub entry: ProfileEntry,
}

#[derive(Debug, Clone)]
pub struct LiveDepEntry {
    pub sched_dep_min: i32,
    pub raw_dep_delay_min: i32,
    pub mean_dep_delay_min: f64,
    pub eff_dep_min: i32,     // sched_dep_min + (mean_dep_delay_min - DOOR_HAIRCUT_MIN).max(0.0).round() as i32
    pub dep_sigma_min: f64,
    pub upper_catch_min: i32, // eff_dep_min + (2.5 * dep_sigma_min).ceil() as i32
    pub is_stop_specific: bool,
    pub entry: ProfileEntry,
}

#[derive(Debug, Clone)]
pub struct AlightLiveEntry {
    pub upper_catch_arr: i32,  // ld.upper_catch_min - disc_walk_min
    pub sched_latest_arr: i32, // ld.sched_dep_min - disc_walk_min
    pub walk_min: i32,         // effective_walk_min
    pub disc_walk_min: i32,    // discovery_walk_min
    pub board_stop: u32,
    pub ld: LiveDepEntry,
}

#[derive(Debug, Clone, Serialize)]
pub struct QueryResult {
    pub origin_name: String,
    pub dest_name: String,
    pub date: String,
    pub mode: TicketMode,
    pub risk_profile: RiskProfile,
    pub theta: f64,
    pub miss_penalty_min: f64,
    pub walk_offset_min: i32,
    pub walk_pace: WalkPace,
    pub active_hub_walks: HashMap<String, i32>,
    pub deadline_min: Option<i32>,
    pub fastest_expected_duration_min: f64,
    pub target_duration_bound_min: f64,
    pub subgraph_trips: usize,
    pub subgraph_connections: usize,
    pub query_ms: f64,
    pub delay_bin_upper: Vec<i32>,
    pub delay_bin_labels: Vec<String>,
    pub itineraries: Vec<ResilientItinerary>,
    pub best_tradeoff_id: Option<String>,
    pub best_reliable_id: Option<String>,
    pub best_mean_id: Option<String>,
    pub best_cvar90_id: Option<String>,
    pub best_p90_id: Option<String>,
}

fn slug_key(s: &str) -> String {
    s.trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join("_")
}

/// Stable, URL-safe key identifying a transfer pair `(u, v)` for user per-hub overrides (`hub_walks`).
/// Symmetric for cross-zone transfers (`a~b` sorted).
pub fn transfer_override_key(tt: &DayTimetable, u: u32, v: u32) -> String {
    let su = &tt.stations[u as usize];
    let hub_slug_u = slug_key(su.station_key.as_deref().unwrap_or(&su.norm_name));
    if u == v {
        return match su.zone_label.as_deref() {
            Some(z) if !z.is_empty() && z != "main" => format!("{hub_slug_u}:{z}~{z}"),
            _ => hub_slug_u,
        };
    }
    let sv = &tt.stations[v as usize];
    if su.hub_id == sv.hub_id {
        let zu = su.zone_label.as_deref().unwrap_or("main");
        let zv = sv.zone_label.as_deref().unwrap_or("main");
        let (a, b) = if zu <= zv { (zu, zv) } else { (zv, zu) };
        format!("{hub_slug_u}:{a}~{b}")
    } else {
        let hub_slug_v = slug_key(sv.station_key.as_deref().unwrap_or(&sv.norm_name));
        let (a, b) = if hub_slug_u <= hub_slug_v {
            (hub_slug_u, hub_slug_v)
        } else {
            (hub_slug_v, hub_slug_u)
        };
        format!("{a}~{b}")
    }
}

/// Compute effective walk duration for transfer `(u -> v)` incorporating curated/parametric defaults,
/// global pace preset (`Fast` ~30% faster clamped at physical floor, `Relaxed +3m/+5m`), legacy
/// `walk_offset_min`, and per-hub/zone-pair custom `hub_walks` overrides.
pub fn effective_walk_info(
    tt: &DayTimetable,
    u: u32,
    v: u32,
    params: &QueryParams,
) -> (i32, i32, i32, bool, Option<String>, String) {
    let (base_walk, floor_walk, note) = tt.base_walk_and_floor(u, v);
    let override_key = transfer_override_key(tt, u, v);

    if let Some(&custom) = params.hub_walks.get(&override_key) {
        return (
            custom.clamp(2, 45),
            base_walk,
            floor_walk,
            true,
            note.map(|s| s.to_string()),
            override_key,
        );
    }
    // For same-zone transfers on a named zone (e.g. berlin_hbf:oben~oben), also allow hub-level key fallback
    if u == v {
        let su = &tt.stations[u as usize];
        let hub_only = slug_key(su.station_key.as_deref().unwrap_or(&su.norm_name));
        if let Some(&custom) = params.hub_walks.get(&hub_only) {
            return (
                custom.clamp(2, 45),
                base_walk,
                floor_walk,
                true,
                note.map(|s| s.to_string()),
                override_key,
            );
        }
    }

    let eff = match params.walk_pace {
        WalkPace::Fast => ((base_walk as f64 * 0.70).round() as i32).max(floor_walk).max(2),
        WalkPace::Relaxed3 => base_walk + 3,
        WalkPace::Relaxed5 => base_walk + 5,
        WalkPace::Normal => {
            if params.walk_offset_min < 0 {
                (base_walk + params.walk_offset_min).max(floor_walk).max(2)
            } else if params.walk_offset_min > 0 {
                base_walk + params.walk_offset_min
            } else {
                base_walk
            }
        }
    };
    (
        eff,
        base_walk,
        floor_walk,
        false,
        note.map(|s| s.to_string()),
        override_key,
    )
}

#[inline]
fn effective_walk_min(tt: &DayTimetable, u: u32, v: u32, params: &QueryParams) -> i32 {
    if params.hub_walks.is_empty() {
        let (base_walk, floor_walk, _) = tt.base_walk_and_floor(u, v);
        return match params.walk_pace {
            WalkPace::Fast => ((base_walk as f64 * 0.70).round() as i32).max(floor_walk).max(2),
            WalkPace::Relaxed3 => base_walk + 3,
            WalkPace::Relaxed5 => base_walk + 5,
            WalkPace::Normal => {
                if params.walk_offset_min < 0 {
                    (base_walk + params.walk_offset_min).max(floor_walk).max(2)
                } else if params.walk_offset_min > 0 {
                    base_walk + params.walk_offset_min
                } else {
                    base_walk
                }
            }
        };
    }
    effective_walk_info(tt, u, v, params).0
}

/// Transfer reachability cutoff used during Stage 2 DP and Stage 3 itinerary extraction.
///
/// Decoupled from `effective_walk_info` (Monte Carlo scoring walk time) so default
/// `WalkPace::Normal` still discovers DB-tight transfers (`~70%` of base, clamped to `floor_walk`,
/// matching DB Navigator's real MUZ even under small `+1–2m` live delays) and scores them
/// honestly with `Normal` walk distributions, while `WalkPace::Fast` opens down to `floor_walk`.
#[inline]
fn discovery_walk_min(tt: &DayTimetable, u: u32, v: u32, params: &QueryParams) -> i32 {
    if !params.hub_walks.is_empty() {
        let key = transfer_override_key(tt, u, v);
        if params.hub_walks.contains_key(&key) {
            return effective_walk_info(tt, u, v, params).0;
        }
        if u == v {
            let su = &tt.stations[u as usize];
            let hub_only = slug_key(su.station_key.as_deref().unwrap_or(&su.norm_name));
            if params.hub_walks.contains_key(&hub_only) {
                return effective_walk_info(tt, u, v, params).0;
            }
        }
    }
    if u != v {
        // Cross-zone hub footpaths (e.g. Stuttgart Hbf main~tief 12m) honor official walk times.
        return effective_walk_min(tt, u, v, params);
    }
    let (base_walk, floor_walk, _) = tt.base_walk_and_floor(u, v);
    match params.walk_pace {
        WalkPace::Normal if params.walk_offset_min <= 0 => ((base_walk as f64 * 0.70).round() as i32)
            .min((base_walk + params.walk_offset_min).max(floor_walk))
            .max(floor_walk)
            .max(2),
        WalkPace::Fast => floor_walk.max(2),
        _ => effective_walk_min(tt, u, v, params),
    }
}

#[inline]
fn entropic_combine_two(p1: f64, v1: f64, p2: f64, v2: f64, theta: f64) -> f64 {
    if theta <= 1e-6 {
        p1 * v1 + p2 * v2
    } else {
        let m = v1.max(v2);
        let s = p1 * (theta * (v1 - m)).exp() + p2 * (theta * (v2 - m)).exp();
        if s <= 1e-300 {
            m
        } else {
            m + s.ln() / theta
        }
    }
}

#[inline]
fn entropic_combine_arrays(probs: &[f64], vals: &[f64], count: usize, p_sum: f64, theta: f64) -> f64 {
    if count == 0 || p_sum <= 1e-12 {
        return 1e12;
    }
    if count == 1 {
        return vals[0];
    }
    if theta <= 1e-6 {
        let mut s = 0.0;
        for i in 0..count {
            s += probs[i] * vals[i];
        }
        s / p_sum
    } else {
        let mut m = f64::NEG_INFINITY;
        for &v in &vals[..count] {
            if v > m {
                m = v;
            }
        }
        let mut s = 0.0;
        for i in 0..count {
            s += probs[i] * (theta * (vals[i] - m)).exp();
        }
        m + (s / p_sum).max(1e-300).ln() / theta
    }
}

#[inline]
fn is_better_stage2(
    cand_ent: f64,
    cand_sota: f64,
    cur_ent: f64,
    cur_sota: f64,
    deadline_mode: bool,
    ent_eps: f64,
) -> bool {
    if deadline_mode {
        const SOTA_EPS: f64 = 1e-6;
        if cand_sota > cur_sota + SOTA_EPS {
            return true;
        }
        if cur_sota > cand_sota + SOTA_EPS {
            return false;
        }
        cand_ent + ent_eps < cur_ent
    } else {
        cand_ent + ent_eps < cur_ent
    }
}

pub fn lookup_profile(profile: &[ProfileEntry], ready_time: i32) -> Option<&ProfileEntry> {
    if profile.is_empty() {
        return None;
    }
    let idx = profile.partition_point(|e| e.dep_min < ready_time);
    profile.get(idx)
}

pub fn lookup_alight_profile(profile: &[AlightEntry], arr_time: i32) -> Option<&AlightEntry> {
    if profile.is_empty() {
        return None;
    }
    let idx = profile.partition_point(|e| e.latest_arr < arr_time);
    profile.get(idx)
}

/// Look up the best fallback departure if the Leg-0 train departing `origin_stop` at `dep0` is canceled,
/// considering both later departures at `origin_stop` (`ready = dep0 + 1`) and footpath-linked sibling
/// sub-hubs (`ready = dep0 + effective_walk_min(origin_stop, sibling)`).
pub fn lookup_origin_cancel_fallback<'a>(
    tt: &DayTimetable,
    stop_prof_round: &'a [Vec<ProfileEntry>],
    origin_stop: u32,
    dep0: i32,
    canceled_trip_idx: Option<u32>,
    params: &QueryParams,
) -> Option<&'a ProfileEntry> {
    let pick_from = |prof: &'a [ProfileEntry], ready: i32| -> Option<&'a ProfileEntry> {
        let idx = prof.partition_point(|e| e.dep_min < ready);
        prof[idx..].iter().find(|e| Some(e.trip_idx) != canceled_trip_idx)
    };
    let mut best = pick_from(&stop_prof_round[origin_stop as usize], dep0 + 1);
    if let Some(fps) = tt.footpaths.get(origin_stop as usize) {
        for fp in fps {
            let w = effective_walk_min(tt, origin_stop, fp.to_stop, params).max(1);
            if let Some(cand) = pick_from(&stop_prof_round[fp.to_stop as usize], dep0 + w) {
                let take = match best {
                    None => true,
                    Some(cur) => {
                        cand.entropic_arr + 0.01 < cur.entropic_arr
                            || ((cand.entropic_arr - cur.entropic_arr).abs() <= 0.01 && cand.dep_min < cur.dep_min)
                    }
                };
                if take {
                    best = Some(cand);
                }
            }
        }
    }
    best
}

#[inline]
fn lookup_profile_rev(rev_profile: &[ProfileEntry], ready_time: i32) -> Option<&ProfileEntry> {
    let n = rev_profile.len();
    if n == 0 {
        return None;
    }
    if rev_profile[n - 1].dep_min >= ready_time {
        return Some(&rev_profile[n - 1]);
    }
    if n >= 2 && rev_profile[n - 2].dep_min >= ready_time {
        return Some(&rev_profile[n - 2]);
    }
    let idx = rev_profile.partition_point(|e| e.dep_min >= ready_time);
    if idx == 0 {
        None
    } else {
        Some(&rev_profile[idx - 1])
    }
}

/// End-of-round materialization of `alight_profiles[r][v]` for nodes `v` with outgoing footpaths.
/// Merges `stop_profiles[r][v]` (shifted by `w(v, v)`) and all footpath neighbors `stop_profiles[r][w]`
/// (shifted by `w(v, w)`) into a single Pareto-optimal profile indexed by `latest_arr`, preserving
/// exact Bellman optimality in O(log K) per Stage 2 lookup.
fn build_alight_profiles_for_round(
    tt: &DayTimetable,
    stop_prof_round: &[Vec<ProfileEntry>],
    in_corridor: &[bool],
    params: &QueryParams,
    deadline_mode: bool,
) -> Vec<Vec<AlightEntry>> {
    let n_stops = tt.stations.len();
    let mut out: Vec<Vec<AlightEntry>> = vec![Vec::new(); n_stops];
    if tt.footpaths.len() != n_stops {
        return out;
    }

    for v in 0..n_stops {
        if !in_corridor[v] {
            continue;
        }
        let fps = &tt.footpaths[v];
        if fps.is_empty() {
            continue;
        }
        let mut cap = stop_prof_round[v].len();
        for fp in fps {
            cap += stop_prof_round[fp.to_stop as usize].len();
        }
        if cap == 0 {
            continue;
        }
        let mut cands: Vec<AlightEntry> = Vec::with_capacity(cap);
        let w_eff_self = effective_walk_min(tt, v as u32, v as u32, params);
        let w_disc_self = discovery_walk_min(tt, v as u32, v as u32, params);
        for e in &stop_prof_round[v] {
            cands.push(AlightEntry {
                latest_arr: e.dep_min - w_disc_self,
                walk_min: w_eff_self,
                disc_walk_min: w_disc_self,
                board_stop: v as u32,
                entry: e.clone(),
            });
        }
        for fp in fps {
            let w_eff_fp = effective_walk_min(tt, v as u32, fp.to_stop, params);
            let w_disc_fp = discovery_walk_min(tt, v as u32, fp.to_stop, params);
            for e in &stop_prof_round[fp.to_stop as usize] {
                cands.push(AlightEntry {
                    latest_arr: e.dep_min - w_disc_fp,
                    walk_min: w_eff_fp,
                    disc_walk_min: w_disc_fp,
                    board_stop: fp.to_stop,
                    entry: e.clone(),
                });
            }
        }
        if cands.is_empty() {
            continue;
        }
        cands.sort_by(|a, b| {
            a.latest_arr
                .cmp(&b.latest_arr)
                .then_with(|| {
                    if deadline_mode {
                        b.entry
                            .sota_prob
                            .partial_cmp(&a.entry.sota_prob)
                            .unwrap()
                            .then_with(|| a.entry.entropic_arr.partial_cmp(&b.entry.entropic_arr).unwrap())
                    } else {
                        a.entry.entropic_arr.partial_cmp(&b.entry.entropic_arr).unwrap()
                    }
                })
                .then_with(|| a.entry.trip_idx.cmp(&b.entry.trip_idx))
                .then_with(|| a.entry.board_leg.cmp(&b.entry.board_leg))
                .then_with(|| a.board_stop.cmp(&b.board_stop))
        });

        let mut rev: Vec<AlightEntry> = Vec::with_capacity(cands.len());
        for cand in cands.into_iter().rev() {
            if let Some(last) = rev.last_mut() {
                if last.latest_arr == cand.latest_arr {
                    if is_better_stage2(
                        cand.entry.entropic_arr,
                        cand.entry.sota_prob,
                        last.entry.entropic_arr,
                        last.entry.sota_prob,
                        deadline_mode,
                        0.0,
                    ) {
                        *last = cand;
                    }
                } else if is_better_stage2(
                    cand.entry.entropic_arr,
                    cand.entry.sota_prob,
                    last.entry.entropic_arr,
                    last.entry.sota_prob,
                    deadline_mode,
                    0.01,
                ) {
                    rev.push(cand);
                }
            } else {
                rev.push(cand);
            }
        }
        rev.reverse();
        out[v] = rev;
    }
    out
}

/// End-of-round materialization of `alight_live_entries[r][v]` for stops `v` with outgoing footpaths.
/// Merges delayed departures from `v` itself (walk `w(v, v)`) and all footpath neighbors `fp.to_stop`
/// (walk `w(v, fp.to_stop)`), sorted by `upper_catch_arr` for $O(\log K)$ binary search.
fn build_alight_live_entries_for_round(
    tt: &DayTimetable,
    live_dep_round: &[Vec<LiveDepEntry>],
    in_corridor: &[bool],
    params: &QueryParams,
) -> Vec<Vec<AlightLiveEntry>> {
    let n_stops = tt.stations.len();
    let mut out: Vec<Vec<AlightLiveEntry>> = vec![Vec::new(); n_stops];
    if tt.footpaths.len() != n_stops {
        return out;
    }
    for v in 0..n_stops {
        if !in_corridor[v] {
            continue;
        }
        let fps = &tt.footpaths[v];
        if fps.is_empty() {
            continue;
        }
        let any_live = !live_dep_round[v].is_empty()
            || fps
                .iter()
                .any(|fp| !live_dep_round[fp.to_stop as usize].is_empty());
        if !any_live {
            continue;
        }
        let mut cands: Vec<AlightLiveEntry> = Vec::new();
        let w_eff_self = effective_walk_min(tt, v as u32, v as u32, params);
        let w_disc_self = discovery_walk_min(tt, v as u32, v as u32, params);
        for ld in &live_dep_round[v] {
            cands.push(AlightLiveEntry {
                upper_catch_arr: ld.upper_catch_min - w_disc_self,
                sched_latest_arr: ld.sched_dep_min - w_disc_self,
                walk_min: w_eff_self,
                disc_walk_min: w_disc_self,
                board_stop: v as u32,
                ld: ld.clone(),
            });
        }
        for fp in fps {
            let w_eff_fp = effective_walk_min(tt, v as u32, fp.to_stop, params);
            let w_disc_fp = discovery_walk_min(tt, v as u32, fp.to_stop, params);
            for ld in &live_dep_round[fp.to_stop as usize] {
                cands.push(AlightLiveEntry {
                    upper_catch_arr: ld.upper_catch_min - w_disc_fp,
                    sched_latest_arr: ld.sched_dep_min - w_disc_fp,
                    walk_min: w_eff_fp,
                    disc_walk_min: w_disc_fp,
                    board_stop: fp.to_stop,
                    ld: ld.clone(),
                });
            }
        }
        cands.sort_by_key(|a| {
            (
                a.upper_catch_arr,
                a.sched_latest_arr,
                a.ld.entry.trip_idx,
                a.ld.entry.board_leg,
                a.board_stop,
            )
        });
        out[v] = cands;
    }
    out
}

/// Stage 1: Multi-source time-slack corridor pruning via precomputed static minimum-travel-time Dijkstra.
fn extract_corridor_subgraph(
    tt: &DayTimetable,
    origin_nodes: &[u32],
    dest_nodes: &[u32],
    max_rounds: usize,
    allow_ld: bool,
) -> (Vec<Connection>, Vec<u32>, Vec<bool>) {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let n_stops = tt.stations.len();
    let has_precomputed = tt.static_fwd_all.len() == n_stops && tt.static_bwd_all.len() == n_stops;

    let fallback_fwd: Vec<Vec<(u32, i32)>>;
    let fallback_bwd: Vec<Vec<(u32, i32)>>;
    let (fwd_adj, bwd_adj): (&[Vec<(u32, i32)>], &[Vec<(u32, i32)>]) = if has_precomputed {
        if allow_ld {
            (&tt.static_fwd_all, &tt.static_bwd_all)
        } else {
            (&tt.static_fwd_reg, &tt.static_bwd_reg)
        }
    } else {
        let mut fm: Vec<HashMap<u32, i32>> = vec![HashMap::new(); n_stops];
        let mut bm: Vec<HashMap<u32, i32>> = vec![HashMap::new(); n_stops];
        for c in &tt.connections {
            if (!allow_ld && c.is_long_distance) || c.from_stop == c.to_stop {
                continue;
            }
            let dur = (c.arr_min - c.dep_min).max(1) + 2;
            fm[c.from_stop as usize]
                .entry(c.to_stop)
                .and_modify(|d| *d = (*d).min(dur))
                .or_insert(dur);
            bm[c.to_stop as usize]
                .entry(c.from_stop)
                .and_modify(|d| *d = (*d).min(dur))
                .or_insert(dur);
        }
        if tt.footpaths.len() == n_stops {
            for (u, fps) in tt.footpaths.iter().enumerate() {
                for fp in fps {
                    let w = fp.walk_min.max(1);
                    fm[u].entry(fp.to_stop).and_modify(|d| *d = (*d).min(w)).or_insert(w);
                    bm[fp.to_stop as usize]
                        .entry(u as u32)
                        .and_modify(|d| *d = (*d).min(w))
                        .or_insert(w);
                }
            }
        }
        fallback_fwd = fm.into_iter().map(|m| m.into_iter().collect()).collect();
        fallback_bwd = bm.into_iter().map(|m| m.into_iter().collect()).collect();
        (&fallback_fwd, &fallback_bwd)
    };

    let dijkstra = |starts: &[u32], adj: &[Vec<(u32, i32)>]| -> Vec<i32> {
        let mut dist = vec![i32::MAX / 4; n_stops];
        let mut heap = BinaryHeap::new();
        for &s in starts {
            if (s as usize) < n_stops && dist[s as usize] > 0 {
                dist[s as usize] = 0;
                heap.push(Reverse((0i32, s)));
            }
        }
        while let Some(Reverse((d, u))) = heap.pop() {
            if d > dist[u as usize] {
                continue;
            }
            for &(v, w) in &adj[u as usize] {
                let nd = d + w;
                if nd < dist[v as usize] {
                    dist[v as usize] = nd;
                    heap.push(Reverse((nd, v)));
                }
            }
        }
        dist
    };

    let d_orig = dijkstra(origin_nodes, fwd_adj);
    let d_dest = dijkstra(dest_nodes, bwd_adj);
    let t_opt = dest_nodes
        .iter()
        .filter_map(|&t| d_orig.get(t as usize).copied())
        .min()
        .unwrap_or(i32::MAX / 4);

    if t_opt >= i32::MAX / 8 {
        return (Vec::new(), Vec::new(), vec![false; n_stops]);
    }

    let slack = (t_opt / 3).clamp(100, 160);
    let max_total = t_opt + slack;

    let _ = max_rounds;
    let in_corridor: Vec<bool> = (0..n_stops)
        .map(|s| d_orig[s] + d_dest[s] <= max_total)
        .collect();

    let n_trips = tt.trips.len();
    let mut kept_flag = vec![false; n_trips];
    let mut kept_trips = Vec::with_capacity(n_trips / 2);
    for t in &tt.trips {
        if !allow_ld && t.is_long_distance {
            continue;
        }
        let mut seen_orig_side = false;
        let mut keep = false;
        for &s in &t.stop_indices {
            if in_corridor[s as usize] {
                if seen_orig_side {
                    keep = true;
                    break;
                }
                seen_orig_side = true;
            }
        }
        if keep {
            kept_flag[t.idx as usize] = true;
            kept_trips.push(t.idx);
        }
    }

    let sub_conns: Vec<Connection> = tt
        .connections
        .iter()
        .filter(|c| {
            kept_flag[c.trip_idx as usize]
                && in_corridor[c.from_stop as usize]
                && in_corridor[c.to_stop as usize]
        })
        .copied()
        .collect();
    (sub_conns, kept_trips, in_corridor)
}

#[inline]
fn bucket_range_mask(lo_min: i32, hi_min: i32) -> u64 {
    let b0 = (lo_min.max(0) >> 5).min(63) as u32;
    let b1 = (hi_min.max(0) >> 5).min(63) as u32;
    if b1 < b0 {
        return 0;
    }
    let width = b1 - b0 + 1;
    let bits = if width >= 64 { u64::MAX } else { (1u64 << width) - 1 };
    bits << b0
}

struct Stage2EvalCtx<'a> {
    tt: &'a DayTimetable,
    model: &'a DelayModel,
    params: &'a QueryParams,
    r: usize,
    theta: f64,
    dp_theta: f64,
    miss_pen: f64,
    deadline_mode: bool,
    prev_round_has_live: bool,
    is_dest: &'a [bool],
    can_alight: &'a [bool],
    same_node_walks: &'a [i32],
    live_dist_slot: &'a [u32],
    live_dist_vec: &'a [Vec<(DelayDist, Option<i32>, bool, Option<f64>)>],
    live_board_can: &'a [Vec<(f32, bool)>],
    stop_profiles: &'a [Vec<Vec<ProfileEntry>>],
    alight_profiles: &'a [Vec<Vec<AlightEntry>>],
    live_dep_entries: &'a [Vec<Vec<LiveDepEntry>>],
    alight_live_entries: &'a [Vec<Vec<AlightLiveEntry>>],
    live_dep_max_lead: &'a [Vec<i32>],
    live_dep_bucket_mask: &'a [Vec<u64>],
    alight_live_max_lead: &'a [Vec<i32>],
    alight_live_bucket_mask: &'a [Vec<u64>],
}

#[inline]
fn stage2_eval_hold_prob(
    tt: &DayTimetable,
    hub_v: u32,
    next_entry: &ProfileEntry,
    deficit_min: f64,
) -> f64 {
    if deficit_min <= 0.0 || deficit_min > 10.0 {
        return 0.0;
    }
    let next_trip = &tt.trips[next_entry.trip_idx as usize];
    let hub_sk = tt.stations[hub_v as usize].station_key.as_deref();
    let gap = next_trip
        .next_corridor_dep_gap_mins
        .get(next_entry.board_leg as usize)
        .copied()
        .unwrap_or(0);
    let hold_policy = tt.systemanschluss_cfg.evaluate_hold_fast(
        hub_sk,
        next_trip.is_long_distance,
        next_entry.dep_min,
        gap,
    );
    let max_hold = if tt.systemanschluss_cfg.policies.is_empty() {
        4.0
    } else {
        hold_policy.map(|p| p.max_hold_min).unwrap_or(0.0)
    };
    if deficit_min > max_hold {
        return 0.0;
    }
    if let Some(pol) = hold_policy {
        crate::gtfs::SystemanschlussHoldsConfig::hold_prob_for_deficit(pol, deficit_min)
    } else if deficit_min <= 2.0 {
        if next_trip.is_long_distance { 0.12 } else { 0.35 }
    } else if next_trip.is_long_distance {
        0.04
    } else {
        0.14
    }
}

#[inline]
fn stage2_eval_swap_prob(
    ctx: &Stage2EvalCtx<'_>,
    hub_v: u32,
    board_stop: u32,
    trip: &Trip,
    arr_leg_idx: usize,
    next_entry: &ProfileEntry,
) -> f64 {
    let (_, base_walk, _, is_override, _, _) =
        effective_walk_info(ctx.tt, hub_v, board_stop, ctx.params);
    if is_override {
        return 0.0;
    }
    let next_trip = &ctx.tt.trips[next_entry.trip_idx as usize];
    let alight_child = trip
        .stop_child_ids
        .get(arr_leg_idx)
        .map(|s| s.as_str())
        .unwrap_or("");
    let board_child = next_trip
        .stop_child_ids
        .get(next_entry.board_leg as usize)
        .map(|s| s.as_str())
        .unwrap_or("");
    ctx.tt.platform_swap_prob_fast(
        hub_v,
        board_stop,
        alight_child,
        board_child,
        &trip.train_cat,
        &next_trip.train_cat,
        base_walk,
    )
}

#[inline]
fn eval_connection_stage2(
    ctx: &Stage2EvalCtx<'_>,
    c: &Connection,
    e_stay: Option<(f64, f64, f64, u16, i32)>,
    live_cand_idxs: &mut Vec<(usize, i32, i32, i32, f64)>,
) -> Option<(f64, f64, f64, u16, i32, f32, bool)> {
    const INF: f64 = 1e12;
    const TRANSFER_FRICTION_MIN: f64 = 4.0;
    let v = c.to_stop;
    let v_is_dest = ctx.is_dest[v as usize];
    let t_idx = c.trip_idx;
    let leg = c.leg_seq as usize;
    let trip = &ctx.tt.trips[t_idx as usize];
    let slot = ctx.live_dist_slot[t_idx as usize];
    let (dist_v, live_arr_delay_v, p_can_board, is_board_canceled, is_alight_canceled) =
        if slot != u32::MAX {
            let ev = &ctx.live_dist_vec[slot as usize];
            let bc = &ctx.live_board_can[slot as usize][leg];
            (
                &ev[leg + 1].0,
                ev[leg + 1].1,
                bc.0,
                bc.1,
                ev[leg + 1].2,
            )
        } else {
            (&trip.dists[leg + 1], None, trip.dists[leg].p_cancel, false, false)
        };
    if is_board_canceled && is_alight_canceled && e_stay.is_none() {
        return None;
    }
    if !is_alight_canceled && !ctx.can_alight[v as usize] && e_stay.is_none() {
        return None;
    }

    let r = ctx.r;
    let (phys_alight, ent_alight, sota_alight, sched_alight): (f64, f64, f64, i32) =
        if is_alight_canceled {
            (INF, INF, 0.0, c.arr_min + 360)
        } else if v_is_dest {
        let first_b = (0..NUM_BINS).find(|&b| dist_v.pmf[b] as f64 > 1e-7);
        let lb_dest = first_b
            .map(|b| (c.arr_min as f64) + ctx.model.meta.bin_centers[b])
            .unwrap_or(c.arr_min as f64);
        if !ctx.deadline_mode && e_stay.is_some_and(|(_, se, _, _, _)| lb_dest >= se) {
            (INF, INF, 0.0, c.arr_min)
        } else {
            let mut probs = [0.0f64; NUM_BINS];
            let mut vals = [0.0f64; NUM_BINS];
            let mut count = 0usize;
            let mut p_sum = 0.0f64;
            let mut phys_sum = 0.0f64;
            let mut sota_sum = 0.0f64;
            for b in 0..NUM_BINS {
                let p = dist_v.pmf[b] as f64;
                if p <= 1e-7 {
                    continue;
                }
                let d = ctx.model.meta.bin_centers[b];
                let arr_b = (c.arr_min as f64) + d;
                probs[count] = p;
                vals[count] = arr_b;
                count += 1;
                p_sum += p;
                phys_sum += p * arr_b;
                if let Some(dl) = ctx.params.deadline_min {
                    if arr_b <= dl as f64 {
                        sota_sum += p;
                    }
                }
            }
            if p_sum > 1e-12 {
                let phys = phys_sum / p_sum;
                let ent = entropic_combine_arrays(&probs, &vals, count, p_sum, ctx.theta);
                let sota = if ctx.deadline_mode { sota_sum / p_sum } else { 1.0 };
                (phys, ent, sota, c.arr_min)
            } else {
                let base = c.arr_min as f64;
                let sota = match ctx.params.deadline_min {
                    Some(dl) if c.arr_min <= dl => 1.0,
                    Some(_) => 0.0,
                    None => 1.0,
                };
                (base, base, sota, c.arr_min)
            }
        }
    } else if r > 0 {
        let has_fps = !ctx.tt.footpaths[v as usize].is_empty();
        let ap = &ctx.alight_profiles[r - 1][v as usize];
        let prev_prof = &ctx.stop_profiles[r - 1][v as usize];
        let min_tr_self = ctx.same_node_walks[v as usize];
        let c_eff_arr = c.arr_min + live_arr_delay_v.unwrap_or(0).max(0);
        let no_live_raw = if !ctx.prev_round_has_live {
            true
        } else {
            let win_mask = bucket_range_mask(c.arr_min, c_eff_arr + 95);
            let live_mask = if has_fps {
                ctx.alight_live_bucket_mask[r - 1][v as usize]
            } else {
                ctx.live_dep_bucket_mask[r - 1][v as usize]
            };
            (live_mask & win_mask) == 0
        };
        let use_alight = !ap.is_empty() || (has_fps && !no_live_raw);
        let no_sched = if use_alight {
            ap.is_empty()
        } else {
            prev_prof.is_empty()
        };

        if no_sched && no_live_raw {
            (INF, INF, 0.0, c.arr_min + 360)
        } else {
            let mut prune_t_min = 0i32;
            let mut prune_min_sched_idx = 0usize;
            let mut prune_min_sched_ent = INF;
            let mut have_prune_sched = false;
            let mut pruned_by_stay = false;
            if !ctx.deadline_mode {
                if let Some((_, se, _, _, _)) = e_stay {
                    let first_delta = (0..NUM_BINS)
                        .find(|&b| dist_v.pmf[b] as f64 > 1e-7)
                        .map(|b| ctx.model.meta.bin_centers[b].round() as i32)
                        .unwrap_or(0);
                    prune_t_min = c.arr_min + first_delta;
                    let (idx, mut ms_ent) = if use_alight {
                        let idx = ap.partition_point(|e| e.latest_arr < prune_t_min);
                        let next_ent = ap
                            .get(idx)
                            .map(|ae| ae.entry.entropic_arr)
                            .unwrap_or(prune_t_min as f64 + 360.0);
                        (idx, next_ent)
                    } else {
                        let req_min = prune_t_min + min_tr_self;
                        let idx = prev_prof.partition_point(|e| e.dep_min < req_min);
                        let next_ent = prev_prof
                            .get(idx)
                            .map(|e| e.entropic_arr)
                            .unwrap_or(prune_t_min as f64 + 360.0);
                        (idx, next_ent)
                    };
                    if idx > 0 && !is_board_canceled {
                        let (prev_e, prev_latest) = if use_alight {
                            (&ap[idx - 1].entry, ap[idx - 1].latest_arr)
                        } else {
                            (&prev_prof[idx - 1], prev_prof[idx - 1].dep_min - min_tr_self)
                        };
                        let deficit = prune_t_min - prev_latest;
                        if prev_e.trip_idx != t_idx && deficit >= 1 && deficit <= 10 && prev_e.entropic_arr < ms_ent {
                            let hold_p = stage2_eval_hold_prob(ctx.tt, v, prev_e, deficit as f64);
                            if hold_p > 1e-4 {
                                let fb_e = ms_ent.min(prune_t_min as f64 + 360.0);
                                let hold_ent = entropic_combine_two(
                                    hold_p,
                                    prev_e.entropic_arr,
                                    1.0 - hold_p,
                                    fb_e,
                                    ctx.dp_theta,
                                );
                                ms_ent = ms_ent.min(hold_ent);
                            }
                        }
                    }
                    prune_min_sched_idx = idx;
                    prune_min_sched_ent = ms_ent;
                    have_prune_sched = true;
                    if no_live_raw
                        && ms_ent.min(prune_t_min as f64 + 360.0) + TRANSFER_FRICTION_MIN >= se
                    {
                        pruned_by_stay = true;
                    }
                }
            }

            if pruned_by_stay {
                (INF, INF, 0.0, c.arr_min + 360)
            } else {
                live_cand_idxs.clear();
                let mut min_sched_latest_arr = i32::MAX;
                let mut max_live_uc = i32::MIN;
                let mut min_live_ent = INF;
                let (prev_live_self, prev_live_ap): (&[LiveDepEntry], &[AlightLiveEntry]) =
                    if ctx.prev_round_has_live {
                        (
                            &ctx.live_dep_entries[r - 1][v as usize],
                            &ctx.alight_live_entries[r - 1][v as usize],
                        )
                    } else {
                        (&[], &[])
                    };
                if !no_live_raw {
                    let max_arr_window = c_eff_arr + 95;
                    if has_fps {
                        let stop_upper =
                            max_arr_window + ctx.alight_live_max_lead[r - 1][v as usize];
                        let start =
                            prev_live_ap.partition_point(|al| al.upper_catch_arr < c.arr_min);
                        for (idx, al) in prev_live_ap[start..].iter().enumerate() {
                            if al.upper_catch_arr > stop_upper {
                                break;
                            }
                            if al.sched_latest_arr < max_arr_window && al.ld.entry.trip_idx != t_idx
                            {
                                let l_ent = al.ld.entry.entropic_arr;
                                if l_ent < min_live_ent {
                                    min_live_ent = l_ent;
                                }
                                if al.sched_latest_arr < min_sched_latest_arr {
                                    min_sched_latest_arr = al.sched_latest_arr;
                                }
                                if al.upper_catch_arr > max_live_uc {
                                    max_live_uc = al.upper_catch_arr;
                                }
                                live_cand_idxs.push((
                                    start + idx,
                                    al.disc_walk_min,
                                    al.sched_latest_arr,
                                    al.upper_catch_arr,
                                    l_ent,
                                ));
                            }
                        }
                    } else {
                        let req_base = c.arr_min + min_tr_self;
                        let max_req = max_arr_window + min_tr_self;
                        let stop_req = max_req + ctx.live_dep_max_lead[r - 1][v as usize];
                        let start =
                            prev_live_self.partition_point(|ld| ld.upper_catch_min < req_base);
                        for (idx, ld) in prev_live_self[start..].iter().enumerate() {
                            if ld.upper_catch_min > stop_req {
                                break;
                            }
                            if ld.sched_dep_min < max_req && ld.entry.trip_idx != t_idx {
                                let sl = ld.sched_dep_min - min_tr_self;
                                let uc = ld.upper_catch_min - min_tr_self;
                                let l_ent = ld.entry.entropic_arr;
                                if l_ent < min_live_ent {
                                    min_live_ent = l_ent;
                                }
                                if sl < min_sched_latest_arr {
                                    min_sched_latest_arr = sl;
                                }
                                if uc > max_live_uc {
                                    max_live_uc = uc;
                                }
                                live_cand_idxs.push((start + idx, min_tr_self, sl, uc, l_ent));
                            }
                        }
                    }
                    if have_prune_sched
                        && prune_min_sched_ent
                            .min(prune_t_min as f64 + 360.0)
                            .min(min_live_ent)
                            + TRANSFER_FRICTION_MIN
                            >= e_stay.unwrap().1
                    {
                        pruned_by_stay = true;
                    } else if !ctx.deadline_mode && live_cand_idxs.len() > 1 {
                        live_cand_idxs.sort_unstable_by(|a, b| a.4.total_cmp(&b.4));
                    }
                }

                if pruned_by_stay {
                    (INF, INF, 0.0, c.arr_min + 360)
                } else {
                    let (start_idx, sched_plan) = if have_prune_sched && prune_t_min == c_eff_arr {
                        if use_alight {
                            (
                                prune_min_sched_idx,
                                ap.get(prune_min_sched_idx)
                                    .map(|ae| (&ae.entry, ae.disc_walk_min)),
                            )
                        } else {
                            (
                                prune_min_sched_idx,
                                prev_prof
                                    .get(prune_min_sched_idx)
                                    .map(|e| (e, min_tr_self)),
                            )
                        }
                    } else if use_alight {
                        let idx = ap.partition_point(|e| e.latest_arr < c_eff_arr);
                        (idx, ap.get(idx).map(|ae| (&ae.entry, ae.disc_walk_min)))
                    } else {
                        let req = c_eff_arr + min_tr_self;
                        let idx = prev_prof.partition_point(|e| e.dep_min < req);
                        (idx, prev_prof.get(idx).map(|e| (e, min_tr_self)))
                    };
                    let mut plan_a_trip_idx = sched_plan.map(|(e, _)| e.trip_idx);
                    let mut plan_a_is_live = false;
                    let mut plan_a_eff_dep = sched_plan.map(|(e, _)| e.dep_min);
                    let mut plan_a_walk = sched_plan.map(|(_, w)| w).unwrap_or(min_tr_self);
                    let mut plan_a_sched_arr = sched_plan
                        .map(|(e, _)| e.sched_arr)
                        .unwrap_or(c.arr_min + 360);
                    let mut best_plan_ent =
                        sched_plan.map(|(e, _)| e.entropic_arr).unwrap_or(INF);
                    let mut best_plan_sota = sched_plan.map(|(e, _)| e.sota_prob).unwrap_or(0.0);

                    if ctx.params.mode != TicketMode::Sparpreis && min_sched_latest_arr < c_eff_arr
                    {
                        let fb_ent_plan = sched_plan
                            .map(|(e, _)| e.entropic_arr)
                            .unwrap_or(c_eff_arr as f64 + 360.0);
                        let fb_sota_plan = sched_plan.map(|(e, _)| e.sota_prob).unwrap_or(0.0);
                        let ent_cutoff = best_plan_ent.min(fb_ent_plan);
                        for &(idx, ld_walk, sl, uc, ld_ent) in live_cand_idxs.iter() {
                            if !ctx.deadline_mode && ld_ent >= ent_cutoff {
                                break;
                            }
                            if c_eff_arr > sl && c_eff_arr <= uc {
                                let ld = if has_fps {
                                    &prev_live_ap[idx].ld
                                } else {
                                    &prev_live_self[idx]
                                };
                                let t_ready_plan = c_eff_arr + ld_walk;
                                let p_catch_nom = analytical_dep_catch_prob(
                                    t_ready_plan as f64,
                                    ld.sched_dep_min,
                                    ld.mean_dep_delay_min,
                                    ld.dep_sigma_min,
                                );
                                let ld_board_stop = if has_fps {
                                    prev_live_ap[idx].board_stop
                                } else {
                                    v
                                };
                                let swap_pen = ctx.tt.hub_platforms_cfg.platform_swap_penalty_min;
                                let p_swap = if p_catch_nom > 1e-4 && swap_pen > 0.0 {
                                    stage2_eval_swap_prob(ctx, v, ld_board_stop, trip, leg + 1, &ld.entry)
                                } else {
                                    0.0
                                };
                                let p_catch = if p_swap > 0.0 {
                                    let p_catch_sw = analytical_dep_catch_prob(
                                        (t_ready_plan as f64) + swap_pen,
                                        ld.sched_dep_min,
                                        ld.mean_dep_delay_min,
                                        ld.dep_sigma_min,
                                    );
                                    (1.0 - p_swap) * p_catch_nom + p_swap * p_catch_sw
                                } else {
                                    p_catch_nom
                                };
                                if p_catch <= 0.05 {
                                    continue;
                                }
                                let p_miss = 1.0 - p_catch;
                                let hassle_plan = ctx.miss_pen * 4.0 * p_miss * p_catch;
                                let cand_ent = entropic_combine_two(
                                    p_catch,
                                    ld_ent,
                                    p_miss,
                                    fb_ent_plan,
                                    ctx.dp_theta,
                                ) + hassle_plan;
                                let cand_sota =
                                    p_catch * ld.entry.sota_prob + p_miss * fb_sota_plan;
                                if plan_a_trip_idx.is_none()
                                    || is_better_stage2(
                                        cand_ent,
                                        cand_sota,
                                        best_plan_ent,
                                        best_plan_sota,
                                        ctx.deadline_mode,
                                        0.0,
                                    )
                                {
                                    best_plan_ent = cand_ent;
                                    best_plan_sota = cand_sota;
                                    plan_a_trip_idx = Some(ld.entry.trip_idx);
                                    plan_a_is_live = true;
                                    plan_a_eff_dep = Some(ld.eff_dep_min);
                                    plan_a_walk = ld_walk;
                                    plan_a_sched_arr = ld.entry.sched_arr;
                                }
                            }
                        }
                    }

                    if plan_a_trip_idx.is_none() {
                        (INF, INF, 0.0, c.arr_min + 360)
                    } else {
                        let excess_wait_hub = plan_a_eff_dep
                            .map(|pd| {
                                let idle_buf = (pd - c_eff_arr - plan_a_walk).max(0);
                                (idle_buf - 8).max(0) as f64
                            })
                            .unwrap_or(0.0);
                        let has_live_cands = !live_cand_idxs.is_empty();
                        let early_pruned = !has_live_cands
                            && !ctx.deadline_mode
                            && have_prune_sched
                            && prune_min_sched_ent.min(prune_t_min as f64 + 360.0)
                                + 0.35 * excess_wait_hub
                                + TRANSFER_FRICTION_MIN
                                >= e_stay.unwrap().1;
                        if early_pruned {
                            (INF, INF, 0.0, c.arr_min + 360)
                        } else {
                            let mut probs = [0.0f64; NUM_BINS];
                            let mut ent_vals = [0.0f64; NUM_BINS];
                            let mut count = 0usize;
                            let mut p_sum = 0.0f64;
                            let mut p_miss_sum = 0.0f64;
                            let mut phys_sum = 0.0f64;
                            let mut sota_sum = 0.0f64;

                            let mut cur_idx = if c_eff_arr == c.arr_min { start_idx } else { 0 };
                            let mut cached_valid_up_to = i32::MIN;
                            // (trip_idx, board_leg, dep_min, latest_arr, board_stop, walk_min, expected_arr, entropic_arr, sota_prob, arr_idx)
                            let mut cached_fb: Option<(u32, u16, i32, i32, u32, i32, f64, f64, f64, usize)> = None;
                            let swap_pen = ctx.tt.hub_platforms_cfg.platform_swap_penalty_min;

                            for b in 0..NUM_BINS {
                                let p = dist_v.pmf[b] as f64;
                                if p <= 1e-7 {
                                    continue;
                                }
                                let delta = ctx.model.meta.bin_centers[b].round() as i32;
                                let t_arr_b = c.arr_min + delta;
                                if t_arr_b > cached_valid_up_to {
                                    if use_alight {
                                        if cur_idx < ap.len() {
                                            if ap[cur_idx].latest_arr < t_arr_b {
                                                cur_idx += ap[cur_idx..]
                                                    .partition_point(|e| e.latest_arr < t_arr_b);
                                            }
                                            if let Some(ae) = ap.get(cur_idx) {
                                                cached_valid_up_to = ae.latest_arr;
                                                cached_fb = Some((
                                                    ae.entry.trip_idx,
                                                    ae.entry.board_leg,
                                                    ae.entry.dep_min,
                                                    ae.latest_arr,
                                                    ae.board_stop,
                                                    ae.disc_walk_min,
                                                    ae.entry.expected_arr,
                                                    ae.entry.entropic_arr,
                                                    ae.entry.sota_prob,
                                                    cur_idx,
                                                ));
                                            } else {
                                                cached_valid_up_to = i32::MAX;
                                                cached_fb = None;
                                            }
                                        } else {
                                            cached_valid_up_to = i32::MAX;
                                            cached_fb = None;
                                        }
                                    } else {
                                        let t_req = t_arr_b + min_tr_self;
                                        if cur_idx < prev_prof.len() {
                                            if prev_prof[cur_idx].dep_min < t_req {
                                                cur_idx += prev_prof[cur_idx..]
                                                    .partition_point(|e| e.dep_min < t_req);
                                            }
                                            if let Some(e) = prev_prof.get(cur_idx) {
                                                let lat = e.dep_min - min_tr_self;
                                                cached_valid_up_to = lat;
                                                cached_fb = Some((
                                                    e.trip_idx,
                                                    e.board_leg,
                                                    e.dep_min,
                                                    lat,
                                                    v,
                                                    min_tr_self,
                                                    e.expected_arr,
                                                    e.entropic_arr,
                                                    e.sota_prob,
                                                    cur_idx,
                                                ));
                                            } else {
                                                cached_valid_up_to = i32::MAX;
                                                cached_fb = None;
                                            }
                                        } else {
                                            cached_valid_up_to = i32::MAX;
                                            cached_fb = None;
                                        }
                                    }
                                }
                                let fallback_inf_arr = (t_arr_b as f64) + 360.0;
                                let (sched_fb_trip, fb_phys_raw, fb_ent_raw, fb_sota_raw) = match cached_fb {
                                    Some((tid, _bl, _dm, _lat, _bs, _wm, ep, ee, es, _idx)) => (Some(tid), ep, ee, es),
                                    None => (None, fallback_inf_arr, fallback_inf_arr, 0.0),
                                };

                                let mut best_phys_b = fb_phys_raw;
                                let mut best_ent_b = fb_ent_raw;
                                let mut best_sota_b = fb_sota_raw;
                                let mut sched_swap_miss_p = 0.0f64;

                                // Platform-swap tail alignment on tight scheduled transfers (0 <= margin < swap_pen)
                                if let Some((tid, bleg, dm, lat, bstop, _wmin, ep, ee, es, fb_idx)) = cached_fb {
                                    let margin = lat - t_arr_b;
                                    if tid != t_idx && margin >= 0 && (margin as f64) < swap_pen && swap_pen > 0.0 {
                                        let fb_pe = ProfileEntry {
                                            trip_idx: tid,
                                            board_leg: bleg,
                                            alight_leg: 0,
                                            rem_rounds: 0,
                                            dep_min: dm,
                                            sched_arr: 0,
                                            expected_arr: ep,
                                            entropic_arr: ee,
                                            sota_prob: es,
                                        };
                                        let p_sw = stage2_eval_swap_prob(ctx, v, bstop, trip, leg + 1, &fb_pe);
                                        if p_sw > 1e-4 {
                                            let (aft_phys, aft_ent, aft_sota) = if use_alight {
                                                ap.get(fb_idx + 1)
                                                    .map(|ae| (ae.entry.expected_arr, ae.entry.entropic_arr, ae.entry.sota_prob))
                                                    .unwrap_or((fallback_inf_arr, fallback_inf_arr, 0.0))
                                            } else {
                                                prev_prof
                                                    .get(fb_idx + 1)
                                                    .map(|e| (e.expected_arr, e.entropic_arr, e.sota_prob))
                                                    .unwrap_or((fallback_inf_arr, fallback_inf_arr, 0.0))
                                            };
                                            if aft_ent > ee {
                                                best_ent_b = entropic_combine_two(
                                                    1.0 - p_sw,
                                                    ee,
                                                    p_sw,
                                                    aft_ent,
                                                    ctx.dp_theta,
                                                );
                                                best_phys_b = (1.0 - p_sw) * ep + p_sw * aft_phys;
                                                best_sota_b = (1.0 - p_sw) * es + p_sw * aft_sota;
                                                sched_swap_miss_p = p_sw;
                                            }
                                        }
                                    }
                                }

                                // Systemanschluss dispatcher hold alignment on tight misses (1 <= deficit <= 10)
                                let mut held_sched: Option<(u32, f64)> = None;
                                let active_idx = cached_fb.map(|x| x.9).unwrap_or(cur_idx);
                                if active_idx > 0 && !is_board_canceled {
                                    let (prev_e, prev_lat, prev_bstop) = if use_alight {
                                        let ae = &ap[active_idx - 1];
                                        (&ae.entry, ae.latest_arr, ae.board_stop)
                                    } else {
                                        let e = &prev_prof[active_idx - 1];
                                        (e, e.dep_min - min_tr_self, v)
                                    };
                                    let deficit = t_arr_b - prev_lat;
                                    if prev_e.trip_idx != t_idx
                                        && deficit >= 1
                                        && deficit <= 10
                                        && prev_e.entropic_arr < best_ent_b
                                    {
                                        let hold_p = stage2_eval_hold_prob(ctx.tt, v, prev_e, deficit as f64);
                                        if hold_p > 1e-4 {
                                            let p_sw = if swap_pen > 0.0 {
                                                stage2_eval_swap_prob(ctx, v, prev_bstop, trip, leg + 1, prev_e)
                                            } else {
                                                0.0
                                            };
                                            let p_hold_catch = hold_p * (1.0 - p_sw);
                                            if p_hold_catch > 1e-4 {
                                                let cand_ent_h = entropic_combine_two(
                                                    p_hold_catch,
                                                    prev_e.entropic_arr,
                                                    1.0 - p_hold_catch,
                                                    best_ent_b,
                                                    ctx.dp_theta,
                                                );
                                                let cand_phys_h = p_hold_catch * prev_e.expected_arr
                                                    + (1.0 - p_hold_catch) * best_phys_b;
                                                let cand_sota_h = p_hold_catch * prev_e.sota_prob
                                                    + (1.0 - p_hold_catch) * best_sota_b;
                                                if is_better_stage2(
                                                    cand_ent_h,
                                                    cand_sota_h,
                                                    best_ent_b,
                                                    best_sota_b,
                                                    ctx.deadline_mode,
                                                    0.0,
                                                ) {
                                                    best_ent_b = cand_ent_h;
                                                    best_phys_b = cand_phys_h;
                                                    best_sota_b = cand_sota_h;
                                                    held_sched = Some((prev_e.trip_idx, p_hold_catch));
                                                }
                                            }
                                        }
                                    }
                                }

                                let fb_phys = best_phys_b;
                                let fb_ent = best_ent_b;
                                let fb_sota = best_sota_b;
                                let mut chosen_ld: Option<(u32, f64)> = None;

                                if has_live_cands
                                    && p >= 1e-3
                                    && t_arr_b > min_sched_latest_arr
                                    && t_arr_b <= max_live_uc
                                    && (ctx.params.mode != TicketMode::Sparpreis
                                        || sched_plan
                                            .is_some_and(|(sp, sp_w)| t_arr_b + sp_w > sp.dep_min))
                                {
                                    for &(idx, ld_walk, sl, uc, ld_ent) in live_cand_idxs.iter() {
                                        if !ctx.deadline_mode && ld_ent >= best_ent_b {
                                            break;
                                        }
                                        if t_arr_b > sl && t_arr_b <= uc {
                                            let ld = if has_fps {
                                                &prev_live_ap[idx].ld
                                            } else {
                                                &prev_live_self[idx]
                                            };
                                            let t_ready = t_arr_b + ld_walk;
                                            let p_catch_nom = analytical_dep_catch_prob(
                                                t_ready as f64,
                                                ld.sched_dep_min,
                                                ld.mean_dep_delay_min,
                                                ld.dep_sigma_min,
                                            );
                                            let ld_board_stop = if has_fps {
                                                prev_live_ap[idx].board_stop
                                            } else {
                                                v
                                            };
                                            let p_swap_ld = if p_catch_nom > 1e-4 && swap_pen > 0.0 {
                                                stage2_eval_swap_prob(
                                                    ctx,
                                                    v,
                                                    ld_board_stop,
                                                    trip,
                                                    leg + 1,
                                                    &ld.entry,
                                                )
                                            } else {
                                                0.0
                                            };
                                            let p_catch = if p_swap_ld > 0.0 {
                                                let p_catch_sw = analytical_dep_catch_prob(
                                                    (t_ready as f64) + swap_pen,
                                                    ld.sched_dep_min,
                                                    ld.mean_dep_delay_min,
                                                    ld.dep_sigma_min,
                                                );
                                                (1.0 - p_swap_ld) * p_catch_nom + p_swap_ld * p_catch_sw
                                            } else {
                                                p_catch_nom
                                            };
                                            if p_catch <= 1e-4 {
                                                continue;
                                            }
                                            let ent_mix = entropic_combine_two(
                                                p_catch,
                                                ld_ent,
                                                1.0 - p_catch,
                                                fb_ent,
                                                ctx.dp_theta,
                                            );
                                            let phys_mix = p_catch * ld.entry.expected_arr
                                                + (1.0 - p_catch) * fb_phys;
                                            let sota_mix = p_catch * ld.entry.sota_prob
                                                + (1.0 - p_catch) * fb_sota;
                                            if is_better_stage2(
                                                ent_mix,
                                                sota_mix,
                                                best_ent_b,
                                                best_sota_b,
                                                ctx.deadline_mode,
                                                0.0,
                                            ) {
                                                best_phys_b = phys_mix;
                                                best_ent_b = ent_mix;
                                                best_sota_b = sota_mix;
                                                chosen_ld = Some((ld.entry.trip_idx, p_catch));
                                            }
                                        }
                                    }
                                }

                                if plan_a_is_live {
                                    if let Some((ld_tid, p_catch)) = chosen_ld {
                                        if Some(ld_tid) == plan_a_trip_idx {
                                            p_miss_sum += p * (1.0 - p_catch);
                                        } else {
                                            p_miss_sum += p;
                                        }
                                    } else {
                                        p_miss_sum += p;
                                    }
                                } else if let Some((ld_tid, p_catch)) = chosen_ld {
                                    if Some(ld_tid) == plan_a_trip_idx {
                                        p_miss_sum += p * (1.0 - p_catch);
                                    } else {
                                        p_miss_sum += p;
                                    }
                                } else if let Some((h_tid, p_hold_c)) = held_sched {
                                    if Some(h_tid) == plan_a_trip_idx {
                                        p_miss_sum += p * (1.0 - p_hold_c);
                                    } else if sched_fb_trip == plan_a_trip_idx {
                                        p_miss_sum += p * (p_hold_c + (1.0 - p_hold_c) * sched_swap_miss_p);
                                    } else {
                                        p_miss_sum += p;
                                    }
                                } else if sched_fb_trip != plan_a_trip_idx {
                                    p_miss_sum += p;
                                } else if sched_swap_miss_p > 0.0 {
                                    p_miss_sum += p * sched_swap_miss_p;
                                }

                                if count > 0 && ent_vals[count - 1] == best_ent_b {
                                    probs[count - 1] += p;
                                } else {
                                    probs[count] = p;
                                    ent_vals[count] = best_ent_b;
                                    count += 1;
                                }
                                p_sum += p;
                                phys_sum += p * best_phys_b;
                                sota_sum += p * best_sota_b;
                            }

                            if p_sum > 1e-12 {
                                let phys = phys_sum / p_sum;
                                let p_miss_rate = (p_miss_sum / p_sum).clamp(0.0, 1.0);
                                let hassle_hub = if ctx.params.mode == TicketMode::Sparpreis {
                                    ctx.miss_pen * p_miss_rate
                                } else {
                                    ctx.miss_pen * 4.0 * p_miss_rate * (1.0 - p_miss_rate)
                                };
                                let ent = entropic_combine_arrays(
                                    &probs,
                                    &ent_vals,
                                    count,
                                    p_sum,
                                    ctx.dp_theta,
                                ) + 0.35 * excess_wait_hub
                                    + hassle_hub
                                    + TRANSFER_FRICTION_MIN;
                                let sota = if ctx.deadline_mode {
                                    sota_sum / p_sum
                                } else {
                                    1.0
                                };
                                (phys, ent, sota, plan_a_sched_arr)
                            } else {
                                (INF, INF, 0.0, c.arr_min + 360)
                            }
                        }
                    }
                }
            }
        }
    } else {
        (INF, INF, 0.0, c.arr_min + 360)
    };

    let alight_reachable = !is_alight_canceled && ent_alight < INF * 0.5;
    let (best_phys, best_ent, best_sota, best_alight_leg, best_sched_arr) = match e_stay {
        Some((sp, se, ss, al, sa)) => {
            if alight_reachable
                && is_better_stage2(ent_alight, sota_alight, se, ss, ctx.deadline_mode, 0.0)
            {
                (phys_alight, ent_alight, sota_alight, (leg + 1) as u16, sched_alight)
            } else {
                (sp, se, ss, al, sa)
            }
        }
        None if alight_reachable => (
            phys_alight,
            ent_alight,
            sota_alight,
            (leg + 1) as u16,
            sched_alight,
        ),
        None => return None,
    };

    Some((
        best_phys,
        best_ent,
        best_sota,
        best_alight_leg,
        best_sched_arr,
        p_can_board,
        !is_board_canceled,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn query_resilient_routes(
    tt: &DayTimetable,
    model: &DelayModel,
    live: &LiveOverlay,
    params: &QueryParams,
) -> QueryResult {
    let t_start = std::time::Instant::now();
    let allow_ld = params.mode != TicketMode::Regional;
    let max_transfers = params.max_transfers.clamp(0, 6);
    let max_rounds = max_transfers + 1;
    let theta = if params.theta.is_finite() {
        params.theta.clamp(0.0, 0.12)
    } else {
        params.risk_profile.default_theta()
    };
    let miss_pen = if params.miss_penalty_min.is_finite() {
        params.miss_penalty_min.clamp(0.0, 60.0)
    } else {
        params.risk_profile.default_miss_penalty()
    };
    let deadline_mode = params.deadline_min.is_some();
    let dp_theta = theta.min(0.03);
    let origin_nodes = params.resolved_origin_nodes();
    let dest_nodes = params.resolved_dest_nodes();
    let origin_name = params
        .origin_label
        .clone()
        .unwrap_or_else(|| tt.stations[origin_nodes[0] as usize].hub_name.clone());
    let dest_name = params
        .dest_label
        .clone()
        .unwrap_or_else(|| tt.stations[dest_nodes[0] as usize].hub_name.clone());

    let eff_params = QueryParams {
        origin_idx: origin_nodes[0],
        dest_idx: dest_nodes[0],
        origin_nodes: origin_nodes.clone(),
        dest_nodes: dest_nodes.clone(),
        theta,
        miss_penalty_min: miss_pen,
        ..params.clone()
    };

    let dest_set: HashSet<u32> = dest_nodes.iter().copied().collect();
    let overlap = origin_nodes.iter().any(|o| dest_set.contains(o));
    if overlap {
        return QueryResult {
            origin_name,
            dest_name,
            date: tt.date_str.clone(),
            mode: params.mode,
            risk_profile: params.risk_profile,
            theta,
            miss_penalty_min: miss_pen,
            walk_offset_min: params.walk_offset_min,
            walk_pace: params.walk_pace,
            active_hub_walks: params.hub_walks.clone(),
            deadline_min: params.deadline_min,
            fastest_expected_duration_min: 0.0,
            target_duration_bound_min: 20.0,
            subgraph_trips: 0,
            subgraph_connections: 0,
            query_ms: 0.0,
            delay_bin_upper: model.meta.bin_upper.clone(),
            delay_bin_labels: model.meta.bin_labels.clone(),
            itineraries: Vec::new(),
            best_tradeoff_id: None,
            best_reliable_id: None,
            best_mean_id: None,
            best_cvar90_id: None,
            best_p90_id: None,
        };
    }

    let (sub_conns, kept_trips, in_corridor) =
        extract_corridor_subgraph(tt, &origin_nodes, &dest_nodes, max_rounds, allow_ld);

    let rtrp_ctx = current_rtrp_context();
    let rtrp_ref = rtrp_ctx
        .as_ref()
        .and_then(|(arc, _)| arc.as_deref())
        .and_then(|o| o.as_ref())
        .filter(|snap| live.is_rtrp_fresh(snap))
        .or_else(|| live.fresh_rtrp_snapshot());
    let sim_overrides: &[crate::realtime::SimOverride] = rtrp_ctx
        .as_ref()
        .map(|(_, ovs)| ovs.as_slice())
        .unwrap_or(&[]);

    let n_trips = tt.trips.len();
    let mut kept_trip_slot: Vec<u32> = vec![u32::MAX; n_trips];
    for (i, &t_idx) in kept_trips.iter().enumerate() {
        kept_trip_slot[t_idx as usize] = i as u32;
    }
    let mut live_dist_slot: Vec<u32> = vec![u32::MAX; n_trips];
    let mut live_dist_vec: Vec<Vec<(DelayDist, Option<i32>, bool, Option<f64>)>> = Vec::new();
    let mut live_board_can: Vec<Vec<(f32, bool)>> = Vec::new();
    let mut live_has_pos_dep: Vec<bool> = Vec::new();
    let mut live_dep_fc_cache: Vec<Vec<Option<Option<LiveDepForecast>>>> = Vec::new();
    let mut any_live_pos_delay = false;
    if !live.by_trip_idx.is_empty() || rtrp_ref.is_some() || !sim_overrides.is_empty() {
        let mut live_jobs: Vec<(u32, Option<&crate::realtime::TripLiveStatus>)> = Vec::new();
        for &t_idx in &kept_trips {
            let st_live = live.by_trip_idx.get(&t_idx);
            let trip = &tt.trips[t_idx as usize];
            let has_rtrp = rtrp_ref
                .is_some_and(|snap| snap.has_trip(&trip.internal_id, &trip.raw_trip_id));
            let has_sim_ov = !sim_overrides.is_empty()
                && sim_overrides.iter().any(|ov| {
                    ov.trip_id == trip.internal_id
                        || (!trip.raw_trip_id.is_empty() && ov.trip_id == trip.raw_trip_id)
                });
            if st_live.is_some() || has_rtrp || has_sim_ov {
                live_dist_slot[t_idx as usize] = live_jobs.len() as u32;
                live_jobs.push((t_idx, st_live));
            }
        }
        let computed: Vec<(
            Vec<(DelayDist, Option<i32>, bool, Option<f64>)>,
            Vec<(f32, bool)>,
            bool,
            Vec<Option<Option<LiveDepForecast>>>,
        )> = live_jobs
            .into_par_iter()
            .map(|(t_idx, st_live_opt)| {
                let trip = &tt.trips[t_idx as usize];
                let live_trip_canceled = st_live_opt.is_some_and(|l| l.canceled);
                let sim_ov = sim_overrides.iter().find(|ov| {
                    ov.trip_id == trip.internal_id
                        || (!trip.raw_trip_id.is_empty() && ov.trip_id == trip.raw_trip_id)
                });
                let live_is_sim = st_live_opt.is_some_and(|l| l.is_simulated);
                let has_pos_delay = if let Some(ov) = sim_ov {
                    !ov.canceled && ov.delay_min >= 3
                } else {
                    st_live_opt.is_some_and(|st_live| {
                        !st_live.canceled
                            && (st_live.delay_min.unwrap_or(0) >= 3
                                || st_live.stop_dep_delays.values().any(|&d| d >= 3)
                                || st_live.stop_arr_delays.values().any(|&d| d >= 3))
                    })
                };
                let mut v = Vec::with_capacity(trip.dists.len());
                let mut bc = Vec::with_capacity(trip.dists.len());
                for (pos, base) in trip.dists.iter().enumerate() {
                    let s_idx = trip.stop_indices[pos] as usize;
                    let stop_skipped = live.is_stop_skipped(tt, t_idx, pos);
                    if in_corridor[s_idx] || live_trip_canceled || stop_skipped {
                        let arr_res = if live_is_sim || live_trip_canceled || stop_skipped {
                            live.effective_dist_with_sigma(model, tt, t_idx, pos, base)
                        } else if let Some(ov) = sim_ov {
                            if ov.canceled {
                                let mut d = base.clone();
                                d.p_cancel = 1.0;
                                (d, Some(ov.delay_min.max(0)), true, None)
                            } else {
                                let obs_delay = ov.delay_min.max(0);
                                if obs_delay == 0 {
                                    let sigma_ot = (2.2 + 0.45 * 10.0_f64.sqrt()).clamp(1.4, 8.0);
                                    let on_time = model.residual_around_observed(0, sigma_ot, base.p_cancel);
                                    let w_live = ((1.0_f64 - 10.0 / 90.0) * 0.65).clamp(0.0, 0.65);
                                    (
                                        DelayModel::blend_dists(&on_time, base, w_live),
                                        Some(0),
                                        false,
                                        None,
                                    )
                                } else {
                                    let sigma = (2.5
                                        + 0.50 * 10.0_f64.sqrt()
                                        + 0.06 * (obs_delay.min(60) as f64))
                                    .clamp(1.5, 14.0);
                                    let conditioned = model.residual_around_observed(
                                        obs_delay,
                                        sigma,
                                        base.p_cancel.max(0.01),
                                    );
                                    (conditioned, Some(obs_delay), false, Some(sigma))
                                }
                            }
                        } else {
                            let rtrp_arr = rtrp_ref.and_then(|snap| {
                                snap.lookup_trip_stop(
                                    &trip.internal_id,
                                    &trip.raw_trip_id,
                                    pos as u16,
                                    Some(false),
                                )
                            });
                            let live_arr_spec = live.stop_specific_arr_delay_at(tt, t_idx, pos);
                            if let Some(ev) = rtrp_arr.filter(|ev| {
                                !live.rtrp_event_contradicts_for_event(tt, ev, live_arr_spec, trip.arr_mins[pos])
                            }) {
                                let shift_min = rtrp_live_shift_min(ev, live_arr_spec);
                                let obs_delay = live_arr_spec
                                    .or_else(|| live.stop_arr_delay_at(tt, t_idx, pos))
                                    .or_else(|| ev.d_obs().map(|d| d.max(0)));
                                if ev.is_canceled() {
                                    let mut d = base.clone();
                                    d.p_cancel = 1.0;
                                    (d, obs_delay, true, None)
                                } else {
                                    (
                                        ev.project_to_delay_dist_15_shifted(model, shift_min),
                                        obs_delay,
                                        false,
                                        None,
                                    )
                                }
                            } else {
                                live.effective_dist_with_sigma(model, tt, t_idx, pos, base)
                            }
                        };
                        let board_can =
                            if live_is_sim || live_trip_canceled || stop_skipped || sim_ov.is_some() {
                                (arr_res.0.p_cancel, arr_res.2)
                            } else if let Some(snap) = rtrp_ref {
                                let rtrp_dep = snap.lookup_trip_stop(
                                    &trip.internal_id,
                                    &trip.raw_trip_id,
                                    pos as u16,
                                    Some(true),
                                );
                                let live_dep_spec = live.stop_specific_dep_delay_at(tt, t_idx, pos);
                                if let Some(ev) = rtrp_dep.filter(|ev| {
                                    !live.rtrp_event_contradicts_for_event(tt, ev, live_dep_spec, trip.dep_mins[pos])
                                }) {
                                    (
                                        arr_res.0.p_cancel.max(ev.effective_p_cancel() as f32),
                                        arr_res.2 || ev.is_canceled(),
                                    )
                                } else {
                                    (arr_res.0.p_cancel, arr_res.2)
                                }
                            } else {
                                (arr_res.0.p_cancel, arr_res.2)
                            };
                        v.push(arr_res);
                        bc.push(board_can);
                    } else {
                        v.push((base.clone(), None, false, None));
                        bc.push((base.p_cancel, false));
                    }
                }
                let fc_cache = if has_pos_delay {
                    if let Some(ov) = sim_ov.filter(|o| !o.canceled && o.delay_min >= 3) {
                        let raw_d = ov.delay_min;
                        let horizon_min = 10.0_f64;
                        let rec_frac = (0.04 * (horizon_min / 30.0).min(1.5)).min(0.08);
                        let mean_delay_min = (raw_d as f64) * (1.0 - rec_frac);
                        let sigma_dep_min = (1.2
                            + 0.45 * horizon_min.sqrt()
                            + 0.05 * (raw_d.min(60) as f64) * (horizon_min / (horizon_min + 10.0)).sqrt())
                        .clamp(1.2, 14.0);
                        let fc = Some(crate::realtime::LiveDepForecast {
                            raw_delay_min: raw_d,
                            is_stop_specific: true,
                            horizon_min,
                            mean_delay_min,
                            sigma_dep_min,
                        });
                        vec![Some(fc); trip.stop_indices.len()]
                    } else {
                        vec![None; trip.stop_indices.len()]
                    }
                } else {
                    Vec::new()
                };
                (v, bc, has_pos_delay, fc_cache)
            })
            .collect();
        live_dist_vec.reserve(computed.len());
        live_board_can.reserve(computed.len());
        live_has_pos_dep.reserve(computed.len());
        live_dep_fc_cache.reserve(computed.len());
        for (v, bc, has_pos_delay, fc_cache) in computed {
            if has_pos_delay {
                any_live_pos_delay = true;
            }
            live_dist_vec.push(v);
            live_board_can.push(bc);
            live_has_pos_dep.push(has_pos_delay);
            live_dep_fc_cache.push(fc_cache);
        }
    }

    let n_stops = tt.stations.len();
    let mut is_origin = vec![false; n_stops];
    let mut is_origin_or_fp = vec![false; n_stops];
    let mut is_dest = vec![false; n_stops];
    for &s in &origin_nodes {
        if (s as usize) < n_stops {
            is_origin[s as usize] = true;
            is_origin_or_fp[s as usize] = true;
            if let Some(fps) = tt.footpaths.get(s as usize) {
                for fp in fps {
                    if (fp.to_stop as usize) < n_stops {
                        is_origin_or_fp[fp.to_stop as usize] = true;
                    }
                }
            }
        }
    }
    for &s in &dest_nodes {
        if (s as usize) < n_stops {
            is_dest[s as usize] = true;
        }
    }

    // Precompute same-node discovery walk cutoffs for O(1) lookup in Stage 2 hot loop
    let same_node_walks: Vec<i32> = (0..n_stops)
        .map(|s| {
            if in_corridor[s] {
                discovery_walk_min(tt, s as u32, s as u32, &eff_params)
            } else {
                0
            }
        })
        .collect();

    let mut stop_profiles: Vec<Vec<Vec<ProfileEntry>>> = vec![vec![Vec::new(); n_stops]; max_rounds];
    let mut alight_profiles: Vec<Vec<Vec<AlightEntry>>> = vec![vec![Vec::new(); n_stops]; max_rounds];
    let mut live_dep_entries: Vec<Vec<Vec<LiveDepEntry>>> = if any_live_pos_delay {
        vec![vec![Vec::new(); n_stops]; max_rounds]
    } else {
        Vec::new()
    };
    let mut live_dep_max_lead: Vec<Vec<i32>> = if any_live_pos_delay {
        vec![vec![0; n_stops]; max_rounds]
    } else {
        Vec::new()
    };
    let mut live_dep_bucket_mask: Vec<Vec<u64>> = if any_live_pos_delay {
        vec![vec![0u64; n_stops]; max_rounds]
    } else {
        Vec::new()
    };
    let mut alight_live_entries: Vec<Vec<Vec<AlightLiveEntry>>> = if any_live_pos_delay {
        vec![vec![Vec::new(); n_stops]; max_rounds]
    } else {
        Vec::new()
    };
    let mut alight_live_max_lead: Vec<Vec<i32>> = if any_live_pos_delay {
        vec![vec![0; n_stops]; max_rounds]
    } else {
        Vec::new()
    };
    let mut alight_live_bucket_mask: Vec<Vec<u64>> = if any_live_pos_delay {
        vec![vec![0u64; n_stops]; max_rounds]
    } else {
        Vec::new()
    };

    #[derive(Clone, Copy)]
    struct OriginCand {
        origin_stop: u32,
        dep_min: i32,
        entropic_arr: f64,
        sota_prob: f64,
        trip_idx: u32,
        board_leg: u16,
        alight_leg: u16,
        round: usize,
    }
    let mut origin_cands: Vec<OriginCand> = Vec::new();
    // (idx, walk_min, sched_latest_arr, upper_catch_arr, entropic_arr)
    let mut round_has_live_dep: Vec<bool> = vec![false; max_rounds];
    let mut live_cand_idxs: Vec<(usize, i32, i32, i32, f64)> = Vec::with_capacity(16);

    let mut trip_best: Vec<Option<(f64, f64, f64, u16, i32)>> = vec![None; kept_trips.len()];
    let mut first_origin_leg: Vec<u16> = vec![u16::MAX; kept_trips.len()];
    let mut trip_conn_counts = vec![0u32; kept_trips.len()];
    for c in &sub_conns {
        let slot = kept_trip_slot[c.trip_idx as usize] as usize;
        trip_conn_counts[slot] += 1;
        if is_origin_or_fp[c.from_stop as usize] && c.leg_seq < first_origin_leg[slot] {
            first_origin_leg[slot] = c.leg_seq;
        }
    }
    let use_par_dp = sub_conns.len() >= 16_000 && max_rounds >= 3;
    let (trip_conn_offsets, trip_conn_idxs, mut conn_best, mut conn_best_round): (
        Vec<u32>,
        Vec<u32>,
        Vec<(f64, f64, f64, u16, i32, f32)>,
        Vec<u8>,
    ) = if use_par_dp {
        let n_kept = kept_trips.len();
        let mut offsets = vec![0u32; n_kept + 1];
        for i in 0..n_kept {
            offsets[i + 1] = offsets[i] + trip_conn_counts[i];
        }
        let mut cursor = offsets[..n_kept].to_vec();
        let mut idxs = vec![0u32; sub_conns.len()];
        for (c_idx, c) in sub_conns.iter().enumerate() {
            let slot = kept_trip_slot[c.trip_idx as usize] as usize;
            let pos = cursor[slot] as usize;
            idxs[pos] = c_idx as u32;
            cursor[slot] += 1;
        }
        (
            offsets,
            idxs,
            vec![(0.0, 0.0, 0.0, 0, 0, 0.0); sub_conns.len()],
            vec![u8::MAX; sub_conns.len()],
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };

    // Stage 2: Round-based Distributional Backward Entropic-Risk MEAT & Exact Transit SOTA
    for r in 0..max_rounds {
        let mut rev_profiles: Vec<Vec<ProfileEntry>> = vec![Vec::new(); n_stops];

        let is_last_round = r + 1 == max_rounds;
        let prev_round_has_live = r > 0 && round_has_live_dep[r - 1];
        let can_alight: Vec<bool> = if r == 0 {
            is_dest.clone()
        } else {
            (0..n_stops)
                .map(|s| {
                    in_corridor[s]
                        && (is_dest[s]
                            || !stop_profiles[r - 1][s].is_empty()
                            || !alight_profiles[r - 1][s].is_empty()
                            || (prev_round_has_live
                                && (!live_dep_entries[r - 1][s].is_empty()
                                    || !alight_live_entries[r - 1][s].is_empty())))
                })
                .collect()
        };

        let (prev_lde, cur_lde_opt) = if any_live_pos_delay {
            let (left, right) = live_dep_entries.split_at_mut(r);
            (left as &[Vec<Vec<LiveDepEntry>>], Some(&mut right[0]))
        } else {
            (&[][..], None)
        };
        let (prev_ldml, cur_ldml_opt) = if any_live_pos_delay {
            let (left, right) = live_dep_max_lead.split_at_mut(r);
            (left as &[Vec<i32>], Some(&mut right[0]))
        } else {
            (&[][..], None)
        };
        let (prev_ldbm, cur_ldbm_opt) = if any_live_pos_delay {
            let (left, right) = live_dep_bucket_mask.split_at_mut(r);
            (left as &[Vec<u64>], Some(&mut right[0]))
        } else {
            (&[][..], None)
        };

        let ctx = Stage2EvalCtx {
            tt,
            model,
            params: &eff_params,
            r,
            theta,
            dp_theta,
            miss_pen,
            deadline_mode,
            prev_round_has_live,
            is_dest: &is_dest,
            can_alight: &can_alight,
            same_node_walks: &same_node_walks,
            live_dist_slot: &live_dist_slot,
            live_dist_vec: &live_dist_vec,
            live_board_can: &live_board_can,
            stop_profiles: &stop_profiles,
            alight_profiles: &alight_profiles,
            live_dep_entries: prev_lde,
            alight_live_entries: &alight_live_entries,
            live_dep_max_lead: prev_ldml,
            live_dep_bucket_mask: prev_ldbm,
            alight_live_max_lead: &alight_live_max_lead,
            alight_live_bucket_mask: &alight_live_bucket_mask,
        };

        let mut cur_lde = cur_lde_opt;
        let mut cur_ldml = cur_ldml_opt;
        let mut cur_ldbm = cur_ldbm_opt;
        let mut accept_conn = |c: &Connection,
                               best_phys: f64,
                               best_ent: f64,
                               best_sota: f64,
                               best_alight_leg: u16,
                               best_sched_arr: i32,
                               p_can_board: f32| {
            let t_idx = c.trip_idx;
            let leg = c.leg_seq as usize;
            let u = c.from_stop;
            let trip = &tt.trips[t_idx as usize];
            let slot = live_dist_slot[t_idx as usize];

            // Mix boarding cancellation probability at u into stop_profile[r][u]
            let p_can = (p_can_board as f64).clamp(0.0, 0.99);
            let (phys_with_can, ent_with_can, sota_with_can) = if p_can > 0.0 {
                let fb_opt = lookup_profile_rev(&rev_profiles[u as usize], c.dep_min + 1);
                let fb_phys = fb_opt.map(|e| e.expected_arr).unwrap_or(best_phys + 120.0);
                let fb_ent = fb_opt.map(|e| e.entropic_arr).unwrap_or(best_ent + 120.0);
                let fb_sota = fb_opt.map(|e| e.sota_prob).unwrap_or(0.0);
                let p_keep = 1.0 - p_can;
                let can_hassle = if eff_params.mode == TicketMode::Sparpreis {
                    miss_pen * p_can
                } else {
                    miss_pen * 4.0 * p_can * p_keep
                };
                (
                    p_keep * best_phys + p_can * fb_phys,
                    entropic_combine_two(p_keep, best_ent, p_can, fb_ent, dp_theta) + can_hassle,
                    if deadline_mode {
                        p_keep * best_sota + p_can * fb_sota
                    } else {
                        1.0
                    },
                )
            } else {
                (best_phys, best_ent, best_sota)
            };

            let entry = ProfileEntry {
                dep_min: c.dep_min,
                sched_arr: best_sched_arr,
                expected_arr: phys_with_can,
                entropic_arr: ent_with_can,
                sota_prob: sota_with_can,
                trip_idx: t_idx,
                board_leg: c.leg_seq,
                alight_leg: best_alight_leg,
                rem_rounds: r,
            };

            if !is_last_round && slot != u32::MAX && live_has_pos_dep[slot as usize] {
                let fc_opt = match live_dep_fc_cache[slot as usize][leg] {
                    Some(cached) => cached,
                    None => {
                        let computed = live
                            .dep_delay_forecast(tt, t_idx, leg)
                            .filter(|f| f.raw_delay_min >= 3);
                        live_dep_fc_cache[slot as usize][leg] = Some(computed);
                        computed
                    }
                };
                if let Some(fc) = fc_opt {
                    if fc.raw_delay_min >= 3 {
                        let eff_dep_min = c.dep_min
                            + (fc.mean_delay_min - DOOR_HAIRCUT_MIN).max(0.0).round() as i32;
                        let upper_catch_min = eff_dep_min + (2.5 * fc.sigma_dep_min).ceil() as i32;
                        let strictly_dominated_by_later =
                            lookup_profile_rev(&rev_profiles[u as usize], upper_catch_min)
                                .is_some_and(|later| {
                                    is_better_stage2(
                                        later.entropic_arr,
                                        later.sota_prob,
                                        entry.entropic_arr,
                                        entry.sota_prob,
                                        deadline_mode,
                                        0.0,
                                    )
                                });
                        if !strictly_dominated_by_later && entry.expected_arr >= (eff_dep_min as f64) + 1.0 {
                            let w_self = same_node_walks[u as usize];
                            let lead = (upper_catch_min - c.dep_min).max(0);
                            if let (Some(ldml), Some(ldbm), Some(lde)) =
                                (cur_ldml.as_deref_mut(), cur_ldbm.as_deref_mut(), cur_lde.as_deref_mut())
                            {
                                if lead > ldml[u as usize] {
                                    ldml[u as usize] = lead;
                                }
                                ldbm[u as usize] |=
                                    bucket_range_mask(c.dep_min - w_self, upper_catch_min - w_self);
                                lde[u as usize].push(LiveDepEntry {
                                    sched_dep_min: c.dep_min,
                                    raw_dep_delay_min: fc.raw_delay_min,
                                    mean_dep_delay_min: fc.mean_delay_min,
                                    eff_dep_min,
                                    dep_sigma_min: fc.sigma_dep_min,
                                    upper_catch_min,
                                    is_stop_specific: fc.is_stop_specific,
                                    entry: entry.clone(),
                                });
                            }
                        }
                    }
                }
            }

            let rev = &mut rev_profiles[u as usize];
            let mut accepted_in_rev = false;
            if let Some(last) = rev.last_mut() {
                if last.dep_min == c.dep_min {
                    if is_better_stage2(
                        ent_with_can,
                        sota_with_can,
                        last.entropic_arr,
                        last.sota_prob,
                        deadline_mode,
                        0.0,
                    ) {
                        *last = entry;
                        accepted_in_rev = true;
                    }
                } else if is_better_stage2(
                    ent_with_can,
                    sota_with_can,
                    last.entropic_arr,
                    last.sota_prob,
                    deadline_mode,
                    0.01,
                ) {
                    rev.push(entry);
                    accepted_in_rev = true;
                }
            } else {
                rev.push(entry);
                accepted_in_rev = true;
            }

            if accepted_in_rev
                && is_origin[u as usize]
                && trip.service_day_offset == 0
                && c.dep_min >= eff_params.min_dep_min
                && c.dep_min <= eff_params.max_dep_min
            {
                origin_cands.push(OriginCand {
                    origin_stop: u,
                    dep_min: c.dep_min,
                    entropic_arr: ent_with_can,
                    sota_prob: sota_with_can,
                    trip_idx: t_idx,
                    board_leg: c.leg_seq,
                    alight_leg: best_alight_leg,
                    round: r,
                });
            }
        };

        if use_par_dp && r > 0 && !is_last_round {
            let n_kept = kept_trips.len();
            const CHUNK_TRIPS: usize = 128;
            let n_chunks = (n_kept + CHUNK_TRIPS - 1) / CHUNK_TRIPS;
            let chunk_results: Vec<Vec<(u32, f64, f64, f64, u16, i32, f32)>> = (0..n_chunks)
                .into_par_iter()
                .map_init(
                    || Vec::with_capacity(16),
                    |local_live, chunk_idx| {
                        let s0 = chunk_idx * CHUNK_TRIPS;
                        let s1 = (s0 + CHUNK_TRIPS).min(n_kept);
                        let mut out = Vec::with_capacity((s1 - s0) * 4);
                        for t_slot in s0..s1 {
                            let st = trip_conn_offsets[t_slot] as usize;
                            let en = trip_conn_offsets[t_slot + 1] as usize;
                            let mut e_stay = None;
                            for &c_idx in trip_conn_idxs[st..en].iter().rev() {
                                let c = &sub_conns[c_idx as usize];
                                let Some(res) = eval_connection_stage2(&ctx, c, e_stay, local_live)
                                else {
                                    continue;
                                };
                                e_stay = Some((res.0, res.1, res.2, res.3, res.4));
                                if !res.6 || is_dest[c.from_stop as usize] {
                                    continue;
                                }
                                out.push((c_idx, res.0, res.1, res.2, res.3, res.4, res.5));
                            }
                        }
                        out
                    },
                )
                .collect();

            let r_tag = r as u8;
            for chunk in chunk_results {
                for (c_idx, bp, be, bs, bal, bsa, pcan) in chunk {
                    let ci = c_idx as usize;
                    conn_best[ci] = (bp, be, bs, bal, bsa, pcan);
                    conn_best_round[ci] = r_tag;
                }
            }
            for (c_idx, c) in sub_conns.iter().enumerate().rev() {
                if conn_best_round[c_idx] != r_tag {
                    continue;
                }
                let (bp, be, bs, bal, bsa, pcan) = conn_best[c_idx];
                accept_conn(c, bp, be, bs, bal, bsa, pcan);
            }
        } else {
            trip_best.fill(None);
            for c in sub_conns.iter().rev() {
                let t_slot = kept_trip_slot[c.trip_idx as usize] as usize;
                if is_last_round && c.leg_seq < first_origin_leg[t_slot] {
                    continue;
                }
                let e_stay = trip_best[t_slot];
                let Some((bp, be, bs, bal, bsa, pcan, can_board)) =
                    eval_connection_stage2(&ctx, c, e_stay, &mut live_cand_idxs)
                else {
                    continue;
                };
                trip_best[t_slot] = Some((bp, be, bs, bal, bsa));
                let u = c.from_stop;
                if !can_board || is_dest[u as usize] {
                    continue;
                }
                if is_last_round && !is_origin_or_fp[u as usize] {
                    continue;
                }
                accept_conn(c, bp, be, bs, bal, bsa, pcan);
            }
        }

        for s in 0..n_stops {
            rev_profiles[s].reverse();
            if any_live_pos_delay && !live_dep_entries[r][s].is_empty() {
                live_dep_entries[r][s].sort_by_key(|ld| {
                    (
                        ld.upper_catch_min,
                        ld.sched_dep_min,
                        ld.entry.trip_idx,
                        ld.entry.board_leg,
                    )
                });
                round_has_live_dep[r] = true;
            }
        }
        stop_profiles[r] = rev_profiles;
        if !is_last_round {
            alight_profiles[r] =
                build_alight_profiles_for_round(tt, &stop_profiles[r], &in_corridor, &eff_params, deadline_mode);
            if any_live_pos_delay && round_has_live_dep[r] {
                alight_live_entries[r] =
                    build_alight_live_entries_for_round(tt, &live_dep_entries[r], &in_corridor, &eff_params);
                for s in 0..n_stops {
                    if !alight_live_entries[r][s].is_empty() {
                        let mut ml = 0i32;
                        let mut mask = 0u64;
                        for al in &alight_live_entries[r][s] {
                            let lead = (al.upper_catch_arr - al.sched_latest_arr).max(0);
                            if lead > ml {
                                ml = lead;
                            }
                            mask |= bucket_range_mask(al.sched_latest_arr, al.upper_catch_arr);
                        }
                        alight_live_max_lead[r][s] = ml;
                        alight_live_bucket_mask[r][s] = mask;
                    }
                }
            }
        }
    }

    // Deduplicate origin candidates: per (trip_idx, board_leg) keep best Stage-2 objective across rounds
    origin_cands.sort_by(|a, b| {
        a.dep_min
            .cmp(&b.dep_min)
            .then_with(|| {
                if deadline_mode {
                    b.sota_prob
                        .partial_cmp(&a.sota_prob)
                        .unwrap()
                        .then_with(|| a.entropic_arr.partial_cmp(&b.entropic_arr).unwrap())
                } else {
                    a.entropic_arr.partial_cmp(&b.entropic_arr).unwrap()
                }
            })
            .then_with(|| a.trip_idx.cmp(&b.trip_idx))
            .then_with(|| a.board_leg.cmp(&b.board_leg))
            .then_with(|| a.round.cmp(&b.round))
    });

    let mut by_trip_dep: HashMap<(u32, u16), OriginCand> = HashMap::new();
    for cand in origin_cands {
        let key = (cand.trip_idx, cand.board_leg);
        by_trip_dep
            .entry(key)
            .and_modify(|cur| {
                let clearly_better = is_better_stage2(
                    cand.entropic_arr,
                    cand.sota_prob,
                    cur.entropic_arr,
                    cur.sota_prob,
                    deadline_mode,
                    0.5,
                );
                let tied_fewer_rounds = if deadline_mode {
                    (cand.sota_prob - cur.sota_prob).abs() <= 5e-4
                        && (cand.entropic_arr - cur.entropic_arr).abs() <= 0.5
                        && cand.round < cur.round
                } else {
                    (cand.entropic_arr - cur.entropic_arr).abs() <= 0.5 && cand.round < cur.round
                };
                if clearly_better || tied_fewer_rounds {
                    *cur = cand;
                }
            })
            .or_insert(cand);
    }

    let mut unique_cands: Vec<OriginCand> = by_trip_dep.into_values().collect();
    unique_cands.sort_by(|a, b| {
        a.dep_min
            .cmp(&b.dep_min)
            .then_with(|| {
                if deadline_mode {
                    b.sota_prob
                        .partial_cmp(&a.sota_prob)
                        .unwrap()
                        .then_with(|| a.entropic_arr.partial_cmp(&b.entropic_arr).unwrap())
                } else {
                    a.entropic_arr.partial_cmp(&b.entropic_arr).unwrap()
                }
            })
            .then_with(|| a.trip_idx.cmp(&b.trip_idx))
            .then_with(|| a.board_leg.cmp(&b.board_leg))
            .then_with(|| a.round.cmp(&b.round))
    });

    // Keep top candidates per departure time, and pre-prune candidates strictly dominated in Stage 2
    // by a later departure within 40m with <= transfers and >=5m better entropic arrival (saves hundreds
    // of wasted Stage-3 MC runs on dead-weight S-Bahn/RB departures at major hubs like Berlin Hbf).
    let mut selected: Vec<OriginCand> = Vec::new();
    for cand in unique_cands {
        let dominated = selected.iter().any(|prev| {
            cand.dep_min == prev.dep_min
                && prev.round <= cand.round
                && prev.entropic_arr <= cand.entropic_arr + 1.0
                && (!deadline_mode || prev.sota_prob >= cand.sota_prob - 0.005)
        });
        if !dominated {
            selected.push(cand);
        }
    }
    if selected.len() > 24 {
        let mut keep = vec![true; selected.len()];
        for i in 0..selected.len() {
            let a = &selected[i];
            for j in (i + 1)..selected.len() {
                let b = &selected[j];
                if b.dep_min - a.dep_min > 40 {
                    break;
                }
                let dl_ok = !deadline_mode || b.sota_prob >= a.sota_prob;
                if dl_ok
                    && b.dep_min > a.dep_min
                    && b.round <= a.round
                    && b.entropic_arr <= a.entropic_arr - 5.0
                {
                    keep[i] = false;
                    break;
                }
            }
        }
        selected = selected
            .into_iter()
            .enumerate()
            .filter_map(|(i, c)| if keep[i] { Some(c) } else { None })
            .collect();
    }

    // Reconstruct full Plan A + Plan B/C fallbacks, deduplicate, then run Stage 3 Correlated Monte Carlo
    let mut cand_itins: Vec<ResilientItinerary> = Vec::with_capacity(selected.len());
    let mut seen_signatures: HashSet<String> = HashSet::new();

    for cand in selected {
        let Some(itin) = reconstruct_itinerary(
            tt,
            model,
            live,
            rtrp_ref,
            sim_overrides,
            &live_dist_slot,
            &live_dist_vec,
            &live_board_can,
            &stop_profiles,
            &alight_profiles,
            &live_dep_entries,
            &alight_live_entries,
            cand.origin_stop,
            &is_dest,
            cand.trip_idx,
            cand.board_leg,
            cand.alight_leg,
            cand.round,
            &eff_params,
            max_transfers,
        ) else {
            continue;
        };

        let sig: String = itin
            .legs
            .iter()
            .map(|l| format!("{}@{}", l.trip_id, l.dep_min))
            .collect::<Vec<_>>()
            .join("|");
        if !seen_signatures.insert(sig) {
            continue;
        }
        cand_itins.push(itin);
    }

    // Stage 3: Vectorized Correlated Monte Carlo Re-Scorer (N = 1000) parallelized across candidates
    let mut itineraries: Vec<ResilientItinerary> = cand_itins
        .into_par_iter()
        .map(|mut itin| {
            let (metrics, dur_samples, branch_stats) = rescore_itinerary_with_rtrp_and_feed_ts(
                tt,
                model,
                &itin,
                &stop_profiles,
                &alight_profiles,
                &live_dep_entries,
                &alight_live_entries,
                &eff_params,
                rtrp_ref,
                live.feed_timestamp
                    .or_else(|| live.reference_now_ts.filter(|&t| t >= 0).map(|t| t as u64)),
                sim_overrides,
            );
        let eff_rtrp = rtrp_ref;
        for (leg, meta) in itin.legs.iter_mut().zip(itin.internal_leg_meta.iter()) {
            let is_sim = live
                .by_trip_idx
                .get(&meta.trip_idx)
                .is_some_and(|l| l.is_simulated)
                || sim_overrides
                    .iter()
                    .any(|ov| ov.trip_id == leg.trip_id || ov.trip_id == leg.raw_trip_id);
            let (is_ml, telem_missing) = if is_sim || leg.live_canceled {
                (false, false)
            } else if let Some(snap) = eff_rtrp {
                let arr_ev = snap
                    .lookup_trip_stop(&leg.trip_id, &leg.raw_trip_id, meta.alight_leg, Some(false))
                    .filter(|ev| {
                        let obs = if meta.live_arr_is_non_specific_prop {
                            None
                        } else {
                            leg.live_delay_min
                        };
                        !live.rtrp_event_contradicts_for_event(tt, ev, obs, leg.arr_min)
                    });
                let dep_ev = snap
                    .lookup_trip_stop(&leg.trip_id, &leg.raw_trip_id, meta.board_leg, Some(true))
                    .filter(|ev| {
                        let obs = if meta.live_dep_is_non_specific_prop {
                            None
                        } else {
                            leg.live_dep_delay_min
                        };
                        !live.rtrp_event_contradicts_for_event(tt, ev, obs, leg.dep_min)
                    });
                let tm = arr_ev.is_some_and(|ev| ev.is_telemetry_missing())
                    || dep_ev.is_some_and(|ev| ev.is_telemetry_missing());
                let has_rtrp = arr_ev.is_some() || dep_ev.is_some();
                (has_rtrp && !tm, tm)
            } else {
                (false, false)
            };
            leg.is_ml_forecast = is_ml;
            leg.is_telemetry_missing = telem_missing;
        }
        itin.metrics = metrics;
        itin.internal_dur_samples = dur_samples;
        if let Some(ocf) = itin.origin_cancel_fallbacks.first_mut() {
            ocf.joint_prob = branch_stats.origin_cancel_prob;
        }
        for (hi, tn) in itin.transfer_nodes.iter_mut().enumerate() {
            if let Some(&mc_catch) = branch_stats.hub_catch_probs.get(hi) {
                tn.catch_prob = mc_catch;
            }
            if let Some(&mc_rec_miss) = branch_stats.hub_recovery_miss_probs.get(hi) {
                tn.recovery_miss_prob = mc_rec_miss;
            }
            let inc_arr = itin.legs[hi].arr_min;
            let next_leg_ref = itin.legs.get(hi + 1);
            let next_dep_sched = next_leg_ref.map(|l| l.dep_min).unwrap_or(0);
            let next_meta_fc = itin.internal_leg_meta.get(hi + 1).and_then(|m| m.dep_forecast);
            let live_dep_shift = if let Some(fc) = next_meta_fc.filter(|f| f.raw_delay_min >= 2) {
                (fc.mean_delay_min - DOOR_HAIRCUT_MIN).max(0.0).round() as i32
            } else {
                credited_live_dep_delay(
                    next_leg_ref
                        .and_then(|l| l.live_dep_delay_min)
                        .unwrap_or(0),
                )
                .round() as i32
            };
            let eff_next_dep = next_dep_sched + live_dep_shift;
            let next_expected_arr = next_meta_fc
                .map(|_| itin.effective_arr_min as f64)
                .unwrap_or(itin.scheduled_arr_min as f64);

            let mc_map = branch_stats.hub_fallbacks.get(hi);
            // Materialize any MC-visited fallback not yet present in tn.fallbacks
            if let Some(m) = mc_map {
                let mut missing: Vec<(&String, &crate::montecarlo::McFallbackStats)> = m
                    .iter()
                    .filter(|(tid, st)| {
                        st.joint_prob > 0.0
                            && !tn.fallbacks.iter().any(|fb| &fb.next_trip_id == *tid)
                            && next_leg_ref.is_some_and(|nl| &nl.trip_id != *tid)
                    })
                    .collect();
                missing.sort_by(|a, b| {
                    b.1.joint_prob
                        .partial_cmp(&a.1.joint_prob)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(b.0))
                });
                for (_, st) in missing {
                    let ft = &tt.trips[st.trip_idx as usize];
                    let board_stop = ft.stop_indices[st.board_leg as usize];
                    let prof_entry_opt = stop_profiles
                        .get(st.rem_rounds)
                        .and_then(|v| v.get(board_stop as usize))
                        .and_then(|p| {
                            p.iter()
                                .find(|e| e.trip_idx == st.trip_idx && e.board_leg == st.board_leg)
                        })
                        .or_else(|| {
                            live_dep_entries
                                .get(st.rem_rounds)
                                .and_then(|v| v.get(board_stop as usize))
                                .and_then(|p| {
                                    p.iter().find(|ld| {
                                        ld.entry.trip_idx == st.trip_idx
                                            && ld.entry.board_leg == st.board_leg
                                    })
                                })
                                .map(|ld| &ld.entry)
                        });
                    let synth_entry;
                    let fb_entry = if let Some(pe) = prof_entry_opt {
                        pe
                    } else {
                        synth_entry = ProfileEntry {
                            dep_min: ft.dep_mins[st.board_leg as usize],
                            sched_arr: ft.arr_mins[st.alight_leg as usize],
                            expected_arr: ft.arr_mins[st.alight_leg as usize] as f64,
                            entropic_arr: ft.arr_mins[st.alight_leg as usize] as f64,
                            sota_prob: 1.0,
                            trip_idx: st.trip_idx,
                            board_leg: st.board_leg,
                            alight_leg: st.alight_leg,
                            rem_rounds: st.rem_rounds,
                        };
                        &synth_entry
                    };
                    let fallback_legs = trace_fallback_legs(
                        tt,
                        live,
                        &live_dist_slot,
                        &live_dist_vec,
                        &stop_profiles,
                        &alight_profiles,
                        &live_dep_entries,
                        &alight_live_entries,
                        st.rem_rounds,
                        fb_entry,
                        &is_dest,
                        &eff_params,
                    );
                    let fdep = fb_entry.dep_min;
                    let fb_fc = live.dep_delay_forecast(tt, st.trip_idx, st.board_leg as usize);
                    let fb_raw_dep = fb_fc.map(|f| f.raw_delay_min).filter(|&d| d > 0);
                    let fb_eff_dep = fdep
                        + fb_fc
                            .filter(|f| f.raw_delay_min >= 2)
                            .map(|f| (f.mean_delay_min - DOOR_HAIRCUT_MIN).max(0.0).round() as i32)
                            .unwrap_or(0);
                    let missed_rshort = next_leg_ref.map(|l| l.route_short.clone()).unwrap_or_default();
                    let rshort = if ft.route_short.is_empty() {
                        ft.train_cat.clone()
                    } else {
                        ft.route_short.clone()
                    };
                    let fb_is_delayed_earlier = fdep < (inc_arr + st.walk_min);
                    let dep_gap = fdep - next_dep_sched;
                    let is_crowded_fallback = ft.is_long_distance
                        && next_leg_ref.is_some_and(|l| {
                            l.is_long_distance
                                && (l.live_canceled || l.live_dep_delay_min.unwrap_or(0) >= 30)
                        })
                        && (5..=75).contains(&dep_gap);
                    let fb_sched_arr = fallback_legs
                        .last()
                        .map(|l| l.arr_min)
                        .unwrap_or(fb_entry.sched_arr);
                    let is_rec_fb = st.count > 0 && st.recovery_count * 10 >= st.count;
                    tn.fallbacks.push(FallbackOption {
                        trigger_label: format!(
                            "If {} {:02}:{:02} missed at {}",
                            missed_rshort,
                            (next_dep_sched / 60) % 24,
                            next_dep_sched % 60,
                            tn.hub_name
                        ),
                        next_trip_id: ft.internal_id.clone(),
                        next_route_short: rshort,
                        next_dep_min: fdep,
                        next_live_dep_delay_min: fb_raw_dep,
                        next_eff_dep_min: fb_eff_dep,
                        wait_added_min: fb_eff_dep - eff_next_dep,
                        scheduled_final_arr_min: fb_sched_arr,
                        expected_final_arr_min: (fb_entry.expected_arr * 10.0).round() / 10.0,
                        expected_added_delay_min: ((fb_entry.expected_arr - next_expected_arr).max(0.0) * 10.0).round() / 10.0,
                        trigger_prob: st.joint_prob,
                        joint_prob: st.joint_prob,
                        min_trigger_delay_min: st.min_inc_delay_min,
                        max_trigger_delay_min: st.max_inc_delay_min.max(st.min_inc_delay_min),
                        catch_prob: 1.0,
                        expected_trigger_arr_min: st.mean_trigger_arr_min,
                        missed_route_short: missed_rshort,
                        missed_dep_min: next_dep_sched,
                        walk_min: st.walk_min,
                        is_delayed_earlier_catch: fb_is_delayed_earlier,
                        is_recovery_fallback: is_rec_fb,
                        is_crowded_fallback,
                        fallback_legs,
                    });
                }
            }

            // Sort chronologically before assigning spatial cutoffs for normal transfers
            tn.fallbacks.sort_by(|a, b| {
                (a.next_eff_dep_min - a.walk_min)
                    .cmp(&(b.next_eff_dep_min - b.walk_min))
                    .then_with(|| a.next_eff_dep_min.cmp(&b.next_eff_dep_min))
                    .then_with(|| a.next_trip_id.cmp(&b.next_trip_id))
            });

            let mut prev_next_dep = 0i32;
            let mut prev_walk = tn.min_transfer_min;
            let mut prev_upper = i32::MIN;
            let mut spatial_seen = 0usize;
            for fb in tn.fallbacks.iter_mut() {
                let stats_opt = mc_map.and_then(|m| m.get(&fb.next_trip_id));
                if let Some(st) = stats_opt {
                    fb.joint_prob = st.joint_prob;
                    fb.expected_trigger_arr_min = st.mean_trigger_arr_min;
                    if st.count > 0 {
                        fb.is_recovery_fallback = st.recovery_count * 10 >= st.count;
                    }
                } else {
                    fb.joint_prob = 0.0;
                }
                fb.wait_added_min = fb.next_eff_dep_min - eff_next_dep;

                let interval_catch_prob = |dist: &DelayDist, min_d: i32, max_d: i32| -> f64 {
                    let lo_req = (min_d as f64) - 0.5;
                    let hi_req = (max_d.max(min_d) as f64) + 0.5;
                    let mut denom = 0.0f64;
                    let mut numer = 0.0f64;
                    for b in 0..NUM_BINS {
                        let p = dist.pmf[b] as f64;
                        if p <= 1e-9 {
                            continue;
                        }
                        let (lo, hi) = model.bin_bounds(b);
                        let span = (hi - lo).max(0.5);
                        let d_ov = (hi - lo.max(lo_req)).max(0.0);
                        if d_ov > 0.0 {
                            denom += p * (d_ov / span);
                            let n_ov = (hi.min(hi_req) - lo.max(lo_req)).max(0.0);
                            numer += p * (n_ov / span);
                        }
                    }
                    if denom > 1e-6 {
                        ((numer / denom).clamp(0.0, 1.0) * 1000.0).round() / 1000.0
                    } else {
                        1.0
                    }
                };

                if tn.is_delayed_earlier_catch || fb.is_recovery_fallback || fb.is_delayed_earlier_catch {
                    if let Some(st) = stats_opt {
                        fb.min_trigger_delay_min = st.min_inc_delay_min;
                        fb.max_trigger_delay_min = st.max_inc_delay_min.max(st.min_inc_delay_min);
                        fb.expected_trigger_arr_min = st.mean_trigger_arr_min;
                    }
                    if let Some(dist) = itin.internal_leg_dists.get(hi) {
                        if !fb.is_recovery_fallback && !fb.is_delayed_earlier_catch {
                            fb.catch_prob = interval_catch_prob(
                                dist,
                                fb.min_trigger_delay_min,
                                fb.max_trigger_delay_min,
                            );
                        } else {
                            fb.catch_prob = 1.0;
                        }
                    } else {
                        fb.catch_prob = 1.0;
                    }
                } else {
                    let cutoff = if spatial_seen == 0 {
                        fb.missed_dep_min + live_dep_shift - tn.min_transfer_min + 1
                    } else {
                        (prev_next_dep - prev_walk + 1).max(prev_upper + 1)
                    };
                    spatial_seen += 1;
                    let obs_upper = stats_opt
                        .map(|st| inc_arr + st.max_inc_delay_min)
                        .unwrap_or(i32::MIN);
                    let upper = (fb.next_eff_dep_min - fb.walk_min)
                        .max(obs_upper)
                        .max(cutoff);
                    fb.min_trigger_delay_min = (cutoff - inc_arr).max(1);
                    fb.max_trigger_delay_min = (upper - inc_arr).max(fb.min_trigger_delay_min);
                    fb.expected_trigger_arr_min = fb.expected_trigger_arr_min.max(cutoff).min(upper);

                    if let Some(dist) = itin.internal_leg_dists.get(hi) {
                        fb.catch_prob = interval_catch_prob(
                            dist,
                            fb.min_trigger_delay_min,
                            fb.max_trigger_delay_min,
                        );
                    } else {
                        fb.catch_prob = 1.0;
                    }
                    prev_next_dep = fb.next_eff_dep_min;
                    prev_walk = fb.walk_min;
                    prev_upper = upper;
                }
            }

            // Keep top 3 by joint_prob (retaining at least 1 Plan B if any exist), then sort chronologically
            tn.fallbacks.sort_by(|a, b| {
                b.joint_prob
                    .partial_cmp(&a.joint_prob)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.next_eff_dep_min.cmp(&b.next_eff_dep_min))
                    .then_with(|| a.next_trip_id.cmp(&b.next_trip_id))
            });
            tn.fallbacks.truncate(3);
            tn.fallbacks.sort_by(|a, b| {
                (a.next_eff_dep_min - a.walk_min)
                    .cmp(&(b.next_eff_dep_min - b.walk_min))
                    .then_with(|| a.next_eff_dep_min.cmp(&b.next_eff_dep_min))
                    .then_with(|| a.next_trip_id.cmp(&b.next_trip_id))
            });
        }

        itin.score = if let Some(p_dl) = itin.metrics.prob_arrive_by_deadline {
            (1.0 - p_dl) * 10000.0 + itin.metrics.entropic_score_min
        } else {
            itin.metrics.entropic_score_min
        };
        itin
    })
    .collect();

    // Prune departures strictly dominated by a LATER departure with <= expected arrival, <= P90, <= CVaR90, <= transfers
    itineraries.sort_by(|a, b| {
        a.dep_min
            .cmp(&b.dep_min)
            .then_with(|| a.scheduled_arr_min.cmp(&b.scheduled_arr_min))
            .then_with(|| a.id.cmp(&b.id))
    });
    let non_dominated = itineraries;
    let mut keep_flags = vec![true; non_dominated.len()];
    for i in 0..non_dominated.len() {
        for j in 0..non_dominated.len() {
            if i == j {
                continue;
            }
            let a = &non_dominated[i];
            let b = &non_dominated[j];
            let dl_ok = match (b.metrics.prob_arrive_by_deadline, a.metrics.prob_arrive_by_deadline) {
                (Some(pb), Some(pa)) => pb >= pa - 0.01,
                _ => true,
            };
            let a_not_canceled = !a.legs.iter().any(|l| l.live_canceled || l.p_cancel >= 0.95);
            let a_catchable_earlier_arr = a_not_canceled
                && a.effective_arr_min + 15 <= b.effective_arr_min
                && a.scheduled_arr_min + 15 <= b.scheduled_arr_min
                && (a.metrics.prob_no_missed_transfer >= 0.05
                    || (!a.transfer_nodes.is_empty()
                        && a.legs.iter().zip(a.transfer_nodes.iter()).all(|(leg, tn)| {
                            let live_d = leg.live_delay_min.unwrap_or(0).max(0) as f64;
                            let extra_fc_shift = (leg.expected_arr_delay_min - live_d).max(0.0);
                            tn.effective_buffer_min >= tn.floor_walk_min
                                && (tn.effective_buffer_min as f64 - extra_fc_shift) >= -3.0
                        })));
            let later_and_better = dl_ok
                && !a_catchable_earlier_arr
                && b.dep_min > a.dep_min
                && b.dep_min - a.dep_min <= 45
                && b.transfers <= a.transfers
                && b.metrics.expected_arr_min <= a.metrics.expected_arr_min + 2.5
                && b.metrics.p90_arr_min <= a.metrics.p90_arr_min + 4.0
                && b.metrics.cvar90_arr_min <= a.metrics.cvar90_arr_min + 4.0
                && b.metrics.entropic_score_min <= a.metrics.entropic_score_min + 3.0;
            let same_dep_better = dl_ok
                && b.dep_min == a.dep_min
                && b.transfers <= a.transfers
                && b.metrics.expected_arr_min < a.metrics.expected_arr_min - 0.5
                && b.metrics.cvar90_arr_min <= a.metrics.cvar90_arr_min + 2.0
                && b.metrics.entropic_score_min <= a.metrics.entropic_score_min + 1.0;
            if later_and_better || same_dep_better {
                keep_flags[i] = false;
                break;
            }
        }
    }
    let mut final_itins: Vec<ResilientItinerary> = non_dominated
        .into_iter()
        .enumerate()
        .filter_map(|(i, it)| if keep_flags[i] { Some(it) } else { None })
        .collect();

    if final_itins.len() > 72 {
        let mut by_bucket: std::collections::BTreeMap<i32, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (idx, it) in final_itins.iter().enumerate() {
            by_bucket.entry(it.dep_min / 120).or_default().push(idx);
        }
        let mut top_set: HashSet<usize> = HashSet::new();
        for idxs in by_bucket.values_mut() {
            idxs.sort_by(|&a, &b| {
                final_itins[a]
                    .score
                    .partial_cmp(&final_itins[b].score)
                    .unwrap()
                    .then_with(|| final_itins[a].id.cmp(&final_itins[b].id))
                    .then_with(|| a.cmp(&b))
            });
            for &idx in idxs.iter().take(5) {
                top_set.insert(idx);
            }
        }
        let mut by_score: Vec<usize> = (0..final_itins.len()).collect();
        by_score.sort_by(|&a, &b| {
            final_itins[a]
                .score
                .partial_cmp(&final_itins[b].score)
                .unwrap()
                .then_with(|| final_itins[a].id.cmp(&final_itins[b].id))
                .then_with(|| a.cmp(&b))
        });
        for idx in by_score {
            if top_set.len() >= 72 {
                break;
            }
            top_set.insert(idx);
        }
        final_itins = final_itins
            .into_iter()
            .enumerate()
            .filter_map(|(i, it)| if top_set.contains(&i) { Some(it) } else { None })
            .collect();
    }

    let fastest_exp = final_itins
        .iter()
        .map(|it| it.metrics.expected_duration_min)
        .fold(f64::INFINITY, f64::min);
    let fastest_exp = if fastest_exp.is_finite() { fastest_exp } else { 0.0 };
    let target_bound = fastest_exp + 20.0;

    for it in &mut final_itins {
        it.metrics.delta_vs_fastest_min =
            ((it.metrics.expected_duration_min - fastest_exp).max(0.0) * 10.0).round() / 10.0;
        if !it.internal_dur_samples.is_empty() {
            let within = it.internal_dur_samples.partition_point(|&d| d <= target_bound);
            let p = within as f64 / it.internal_dur_samples.len() as f64;
            it.metrics.prob_within_fastest_20m = (p * 1000.0).round() / 1000.0;
        }
    }

    let n_final = final_itins.len();
    let any_dl_feasible = deadline_mode
        && final_itins
            .iter()
            .any(|it| it.metrics.prob_arrive_by_deadline.unwrap_or(0.0) >= 0.05);
    let mut pareto_flags = vec![true; n_final];
    let mut fsd_dom_by: Vec<Option<String>> = vec![None; n_final];

    for i in 0..n_final {
        let a = &final_itins[i];
        let a_miss = 1.0 - a.metrics.prob_no_missed_transfer;
        let a_dl = a.metrics.prob_arrive_by_deadline.unwrap_or(1.0);
        if any_dl_feasible && a_dl < 0.05 {
            pareto_flags[i] = false;
        }
        let mut best_fsd_candidate: Option<(i32, f64, String)> = None;
        for j in 0..n_final {
            if i == j {
                continue;
            }
            let b = &final_itins[j];
            let b_miss = 1.0 - b.metrics.prob_no_missed_transfer;
            let b_dl = b.metrics.prob_arrive_by_deadline.unwrap_or(1.0);

            if pareto_flags[i] {
                let dl_no_worse = !any_dl_feasible || b_dl >= a_dl - 0.005;
                let dl_strict = any_dl_feasible && b_dl >= a_dl + 0.02;
                let no_worse = dl_no_worse
                    && b.metrics.expected_duration_min <= a.metrics.expected_duration_min + 0.5
                    && b.metrics.cvar90_duration_min <= a.metrics.cvar90_duration_min + 1.0
                    && b_miss <= a_miss + 0.005;
                let strictly_better = dl_strict
                    || b.metrics.expected_duration_min <= a.metrics.expected_duration_min - 2.0
                    || b.metrics.cvar90_duration_min <= a.metrics.cvar90_duration_min - 3.0
                    || b_miss <= a_miss - 0.02;
                if no_worse && strictly_better {
                    pareto_flags[i] = false;
                }
            }

            let fsd_dl_ok = !any_dl_feasible || b_dl >= a_dl - 0.005;
            if fsd_dl_ok
                && b.metrics.expected_duration_min <= a.metrics.expected_duration_min - 5.0
                && !a.internal_dur_samples.is_empty()
                && a.internal_dur_samples.len() == b.internal_dur_samples.len()
            {
                let m = a.internal_dur_samples.len();
                let mut all_leq = true;
                for step in 1..=20 {
                    let q_p = if step == 20 { 0.99 } else { (step as f64) * 0.05 };
                    let idx = ((q_p * (m - 1) as f64).round() as usize).min(m - 1);
                    if b.internal_dur_samples[idx] > a.internal_dur_samples[idx] + 1.0 {
                        all_leq = false;
                        break;
                    }
                }
                if all_leq {
                    let gap = (b.dep_min - a.dep_min).abs();
                    let replace = match &best_fsd_candidate {
                        None => true,
                        Some((best_gap, best_exp, best_id)) => {
                            gap < *best_gap
                                || (gap == *best_gap
                                    && (b.metrics.expected_duration_min < *best_exp
                                        || (b.metrics.expected_duration_min == *best_exp
                                            && b.id < *best_id)))
                        }
                    };
                    if replace {
                        best_fsd_candidate = Some((gap, b.metrics.expected_duration_min, b.id.clone()));
                    }
                }
            }
        }
        if let Some((_, _, dom_id)) = best_fsd_candidate {
            fsd_dom_by[i] = Some(dom_id);
        }
    }
    for i in 0..n_final {
        final_itins[i].metrics.is_pareto_optimal = pareto_flags[i];
        final_itins[i].metrics.is_fsd_dominated = fsd_dom_by[i].is_some();
        final_itins[i].metrics.fsd_dominated_by = fsd_dom_by[i].clone();
    }

    let non_fsd_pool: Vec<&ResilientItinerary> = {
        let f: Vec<&ResilientItinerary> = final_itins.iter().filter(|it| !it.metrics.is_fsd_dominated).collect();
        if f.is_empty() { final_itins.iter().collect() } else { f }
    };
    let best_tradeoff_id = if deadline_mode {
        let max_p_dl = non_fsd_pool
            .iter()
            .filter_map(|it| it.metrics.prob_arrive_by_deadline)
            .fold(0.0f64, f64::max);
        non_fsd_pool
            .iter()
            .copied()
            .filter(|it| it.metrics.prob_arrive_by_deadline.unwrap_or(0.0) >= max_p_dl - 0.005)
            .min_by(|a, b| {
                a.metrics
                    .entropic_score_min
                    .partial_cmp(&b.metrics.entropic_score_min)
                    .unwrap()
                    .then_with(|| {
                        a.metrics
                            .cvar90_duration_min
                            .partial_cmp(&b.metrics.cvar90_duration_min)
                            .unwrap()
                    })
                    .then_with(|| a.id.cmp(&b.id))
            })
            .map(|it| it.id.clone())
    } else {
        non_fsd_pool
            .iter()
            .copied()
            .min_by(|a, b| {
                a.metrics
                    .entropic_score_min
                    .partial_cmp(&b.metrics.entropic_score_min)
                    .unwrap()
                    .then_with(|| {
                        a.metrics
                            .cvar90_duration_min
                            .partial_cmp(&b.metrics.cvar90_duration_min)
                            .unwrap()
                    })
                    .then_with(|| a.id.cmp(&b.id))
            })
            .map(|it| it.id.clone())
    };

    let best_reliable_id = if deadline_mode {
        best_tradeoff_id.clone()
    } else {
        final_itins
            .iter()
            .max_by(|a, b| {
                a.metrics
                    .prob_within_fastest_20m
                    .partial_cmp(&b.metrics.prob_within_fastest_20m)
                    .unwrap()
                    .then_with(|| {
                        b.metrics
                            .cvar90_duration_min
                            .partial_cmp(&a.metrics.cvar90_duration_min)
                            .unwrap()
                    })
                    .then_with(|| {
                        b.metrics
                            .expected_duration_min
                            .partial_cmp(&a.metrics.expected_duration_min)
                            .unwrap()
                    })
                    .then_with(|| b.id.cmp(&a.id))
            })
            .or_else(|| final_itins.first())
            .map(|it| it.id.clone())
    };

    let best_mean_id = final_itins
        .iter()
        .min_by(|a, b| {
            a.metrics
                .expected_duration_min
                .partial_cmp(&b.metrics.expected_duration_min)
                .unwrap()
                .then_with(|| {
                    a.metrics
                        .cvar90_duration_min
                        .partial_cmp(&b.metrics.cvar90_duration_min)
                        .unwrap()
                })
                .then_with(|| a.id.cmp(&b.id))
        })
        .map(|it| it.id.clone());

    let best_cvar90_id = final_itins
        .iter()
        .min_by(|a, b| {
            a.metrics
                .cvar90_duration_min
                .partial_cmp(&b.metrics.cvar90_duration_min)
                .unwrap()
                .then_with(|| {
                    a.metrics
                        .expected_duration_min
                        .partial_cmp(&b.metrics.expected_duration_min)
                        .unwrap()
                })
                .then_with(|| a.id.cmp(&b.id))
        })
        .map(|it| it.id.clone());

    let best_p90_id = final_itins
        .iter()
        .min_by(|a, b| {
            a.metrics
                .p90_duration_min
                .partial_cmp(&b.metrics.p90_duration_min)
                .unwrap()
                .then_with(|| a.id.cmp(&b.id))
        })
        .map(|it| it.id.clone());

    let canceled_itins = recover_canceled_itineraries(
        tt,
        model,
        live,
        &kept_trips,
        &in_corridor,
        &is_origin,
        &is_dest,
        &stop_profiles,
        &alight_profiles,
        &eff_params,
        max_transfers,
        fastest_exp,
        &final_itins,
    );
    if !canceled_itins.is_empty() {
        final_itins.extend(canceled_itins);
        final_itins.sort_by(|a, b| {
            a.dep_min
                .cmp(&b.dep_min)
                .then_with(|| a.is_canceled.cmp(&b.is_canceled))
                .then_with(|| a.scheduled_arr_min.cmp(&b.scheduled_arr_min))
                .then_with(|| a.id.cmp(&b.id))
        });
    }

    let query_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    QueryResult {
        origin_name,
        dest_name,
        date: tt.date_str.clone(),
        mode: params.mode,
        risk_profile: params.risk_profile,
        theta,
        miss_penalty_min: miss_pen,
        walk_offset_min: params.walk_offset_min,
        walk_pace: params.walk_pace,
        active_hub_walks: params.hub_walks.clone(),
        deadline_min: params.deadline_min,
        fastest_expected_duration_min: (fastest_exp * 10.0).round() / 10.0,
        target_duration_bound_min: (target_bound * 10.0).round() / 10.0,
        subgraph_trips: kept_trips.len(),
        subgraph_connections: sub_conns.len(),
        query_ms: (query_ms * 10.0).round() / 10.0,
        delay_bin_upper: model.meta.bin_upper.clone(),
        delay_bin_labels: model.meta.bin_labels.clone(),
        itineraries: final_itins,
        best_tradeoff_id,
        best_reliable_id,
        best_mean_id,
        best_cvar90_id,
        best_p90_id,
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_fallback_legs(
    tt: &DayTimetable,
    live: &LiveOverlay,
    live_dist_slot: &[u32],
    live_dist_vec: &[Vec<(DelayDist, Option<i32>, bool, Option<f64>)>],
    stop_profiles: &[Vec<Vec<ProfileEntry>>],
    alight_profiles: &[Vec<Vec<AlightEntry>>],
    live_dep_entries: &[Vec<Vec<LiveDepEntry>>],
    alight_live_entries: &[Vec<Vec<AlightLiveEntry>>],
    start_round: usize,
    start_entry: &ProfileEntry,
    is_dest: &[bool],
    params: &QueryParams,
) -> Vec<FallbackLeg> {
    let mut out = Vec::new();
    let mut cur = start_entry.clone();
    let mut round = start_round;
    let mut visited_hubs = HashSet::new();
    for _ in 0..8 {
        let trip = &tt.trips[cur.trip_idx as usize];
        let b = cur.board_leg as usize;
        let a = cur.alight_leg as usize;
        if a <= b || a >= trip.stop_indices.len() {
            break;
        }
        let from_stop = trip.stop_indices[b];
        let to_stop = trip.stop_indices[a];
        if out.is_empty() {
            visited_hubs.insert(tt.stations[from_stop as usize].hub_id);
        }
        let to_hub = tt.stations[to_stop as usize].hub_id;
        if visited_hubs.contains(&to_hub) {
            break;
        }
        visited_hubs.insert(to_hub);
        let arr_min = trip.arr_mins[a];
        let slot = live_dist_slot[cur.trip_idx as usize];
        let live_dep_d = live
            .stop_dep_delay_at(tt, cur.trip_idx, b)
            .filter(|&d| d > 0);
        let live_arr_d = if slot != u32::MAX {
            live_dist_vec[slot as usize][a].1
        } else {
            live.stop_arr_delay_at(tt, cur.trip_idx, a)
        }
        .filter(|&d| d > 0);

        out.push(FallbackLeg {
            trip_id: trip.internal_id.clone(),
            from_id: tt.stations[from_stop as usize].gtfs_id.clone(),
            to_id: tt.stations[to_stop as usize].gtfs_id.clone(),
            route_short: if trip.route_short.is_empty() {
                trip.train_cat.clone()
            } else {
                trip.route_short.clone()
            },
            from_name: tt.stations[from_stop as usize].name.clone(),
            to_name: tt.stations[to_stop as usize].name.clone(),
            dep_min: trip.dep_mins[b],
            arr_min,
            live_dep_delay_min: live_dep_d,
            live_arr_delay_min: live_arr_d,
        });
        if is_dest[to_stop as usize] || round == 0 {
            break;
        }
        let eff_dep = trip.dep_mins[b] + live_dep_d.unwrap_or(0);
        let eff_arr = (arr_min + live_arr_d.unwrap_or(0)).max(eff_dep + 1);
        let next_round = round - 1;
        let has_fps = !tt.footpaths[to_stop as usize].is_empty();
        let ap = &alight_profiles[next_round][to_stop as usize];
        let min_tr_self = discovery_walk_min(tt, to_stop, to_stop, params);
        let sched_next: Option<(&ProfileEntry, u32)> = if !ap.is_empty() {
            lookup_alight_profile(ap, eff_arr).map(|ae| (&ae.entry, ae.board_stop))
        } else {
            lookup_profile(&stop_profiles[next_round][to_stop as usize], eff_arr + min_tr_self)
                .map(|e| (e, to_stop))
        };

        let mut chosen_next = sched_next;
        let mut best_exp = sched_next.map(|(e, _)| e.expected_arr).unwrap_or(f64::INFINITY);
        if has_fps {
            if let Some(ap_live) = alight_live_entries
                .get(next_round)
                .and_then(|v| v.get(to_stop as usize))
            {
                let st = ap_live.partition_point(|al| al.upper_catch_arr < eff_arr);
                for al in &ap_live[st..] {
                    if al.sched_latest_arr < eff_arr && al.ld.entry.trip_idx != cur.trip_idx {
                        let p_catch = analytical_dep_catch_prob(
                            (eff_arr + al.disc_walk_min) as f64,
                            al.ld.sched_dep_min,
                            al.ld.mean_dep_delay_min,
                            al.ld.dep_sigma_min,
                        );
                        if p_catch > 0.25 && al.ld.entry.expected_arr < best_exp {
                            best_exp = al.ld.entry.expected_arr;
                            chosen_next = Some((&al.ld.entry, al.board_stop));
                        }
                    }
                }
            }
        } else if let Some(sp_live) = live_dep_entries
            .get(next_round)
            .and_then(|v| v.get(to_stop as usize))
        {
            let req = eff_arr + min_tr_self;
            let st = sp_live.partition_point(|ld| ld.upper_catch_min < req);
            for ld in &sp_live[st..] {
                if ld.sched_dep_min < req && ld.entry.trip_idx != cur.trip_idx {
                    let p_catch = analytical_dep_catch_prob(
                        req as f64,
                        ld.sched_dep_min,
                        ld.mean_dep_delay_min,
                        ld.dep_sigma_min,
                    );
                    if p_catch > 0.25 && ld.entry.expected_arr < best_exp {
                        best_exp = ld.entry.expected_arr;
                        chosen_next = Some((&ld.entry, to_stop));
                    }
                }
            }
        }

        let Some((next, board_stop)) = chosen_next else {
            break;
        };
        if board_stop != to_stop {
            if is_dest[board_stop as usize] {
                break;
            }
            let b_hub = tt.stations[board_stop as usize].hub_id;
            if b_hub != to_hub {
                if visited_hubs.contains(&b_hub) {
                    break;
                }
                visited_hubs.insert(b_hub);
            }
        }
        cur = next.clone();
        round = next_round;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_itinerary(
    tt: &DayTimetable,
    model: &DelayModel,
    live: &LiveOverlay,
    rtrp_ref: Option<&RtrpSnapshot>,
    sim_overrides: &[crate::realtime::SimOverride],
    live_dist_slot: &[u32],
    live_dist_vec: &[Vec<(DelayDist, Option<i32>, bool, Option<f64>)>],
    live_board_can: &[Vec<(f32, bool)>],
    stop_profiles: &[Vec<Vec<ProfileEntry>>],
    alight_profiles: &[Vec<Vec<AlightEntry>>],
    live_dep_entries: &[Vec<Vec<LiveDepEntry>>],
    alight_live_entries: &[Vec<Vec<AlightLiveEntry>>],
    origin_stop: u32,
    is_dest: &[bool],
    first_trip_idx: u32,
    first_board_leg: u16,
    first_alight_leg: u16,
    start_round: usize,
    params: &QueryParams,
    max_transfers: usize,
) -> Option<ResilientItinerary> {
    let mut legs: Vec<LegInfo> = Vec::new();
    let mut leg_dists: Vec<DelayDist> = Vec::new();
    let mut leg_meta: Vec<InternalLegMeta> = Vec::new();
    let mut transfer_nodes: Vec<TransferNode> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    let mut cur_trip_idx = first_trip_idx;
    let mut cur_board = first_board_leg as usize;
    let mut cur_alight = first_alight_leg as usize;
    let mut cur_round = start_round;
    let mut cur_leg_is_delayed_earlier = false;
    let mut visited_hubs: HashSet<u32> = HashSet::new();
    visited_hubs.insert(tt.stations[origin_stop as usize].hub_id);
    let dp_theta = params.theta.min(0.03);
    let deadline_mode = params.deadline_min.is_some();

    for _step in 0..=6 {
        let trip = &tt.trips[cur_trip_idx as usize];
        if cur_alight <= cur_board || cur_alight >= trip.stop_indices.len() {
            return None;
        }
        let from_stop = trip.stop_indices[cur_board];
        let to_stop = trip.stop_indices[cur_alight];
        let to_st = &tt.stations[to_stop as usize];
        let from_st = &tt.stations[from_stop as usize];
        if visited_hubs.contains(&to_st.hub_id) {
            return None;
        }
        visited_hubs.insert(to_st.hub_id);

        let dep_min = trip.dep_mins[cur_board];
        let arr_min = trip.arr_mins[cur_alight];
        let slot = live_dist_slot[cur_trip_idx as usize];
        let (dist, live_d, live_can, arr_sigma_min) = if slot != u32::MAX {
            let ev = &live_dist_vec[slot as usize];
            let bc = &live_board_can[slot as usize];
            (
                &ev[cur_alight].0,
                ev[cur_alight].1,
                ev[cur_alight].2 || bc[cur_board].1,
                ev[cur_alight].3,
            )
        } else {
            (&trip.dists[cur_alight], None, false, None)
        };
        let sim_ov_leg = sim_overrides.iter().find(|ov| {
            ov.trip_id == trip.internal_id
                || (!trip.raw_trip_id.is_empty() && ov.trip_id == trip.raw_trip_id)
        });
        let dep_fc = if let Some(ov) = sim_ov_leg.filter(|o| !o.canceled) {
            let raw_d = ov.delay_min.max(0);
            if raw_d < 3 {
                Some(crate::realtime::LiveDepForecast {
                    raw_delay_min: raw_d,
                    is_stop_specific: true,
                    horizon_min: 10.0,
                    mean_delay_min: raw_d as f64,
                    sigma_dep_min: 1.2,
                })
            } else {
                let horizon_min = 10.0_f64;
                let rec_frac = (0.04 * (horizon_min / 30.0).min(1.5)).min(0.08);
                let mean_delay_min = (raw_d as f64) * (1.0 - rec_frac);
                let sigma_dep_min = (1.2
                    + 0.45 * horizon_min.sqrt()
                    + 0.05 * (raw_d.min(60) as f64) * (horizon_min / (horizon_min + 10.0)).sqrt())
                .clamp(1.2, 14.0);
                Some(crate::realtime::LiveDepForecast {
                    raw_delay_min: raw_d,
                    is_stop_specific: true,
                    horizon_min,
                    mean_delay_min,
                    sigma_dep_min,
                })
            }
        } else if slot != u32::MAX {
            live.dep_delay_forecast(tt, cur_trip_idx, cur_board)
        } else {
            None
        };
        let recoverable_dwell_min: f64 = ((cur_board + 1)..cur_alight)
            .map(|p| {
                let dwell = (trip.dep_mins[p] - trip.arr_mins[p]) as f64;
                let floor = if tt.is_kopfbahnhof_stop(trip.stop_indices[p]) {
                    4.5
                } else {
                    1.0
                };
                (dwell - floor).max(0.0)
            })
            .sum();

        let mean_d = model.mean_delay(dist);
        let board_dist = if slot != u32::MAX {
            &live_dist_vec[slot as usize][cur_board].0
        } else {
            &trip.dists[cur_board]
        };
        let board_exp_arr = model.mean_delay(board_dist).max(0.0);
        let exp_dep_raw = if live_can {
            0.0
        } else if let Some(ov) = sim_ov_leg.filter(|o| !o.canceled) {
            dep_fc
                .as_ref()
                .map(|f| f.mean_delay_min)
                .unwrap_or(ov.delay_min.max(0) as f64)
        } else {
            live.expected_dep_delay_at(model, tt, cur_trip_idx, cur_board, board_exp_arr)
        };
        let p_gt5: f64 = dist.pmf[4..].iter().map(|&x| x as f64).sum();
        let p_gt15: f64 = dist.pmf[7..].iter().map(|&x| x as f64).sum();

        let mut worst_added = to_st.avg_added_delay;
        let mut worst_name = to_st.hub_name.clone();
        for pos in (cur_board + 1)..=cur_alight {
            let st = &tt.stations[trip.stop_indices[pos] as usize];
            if st.avg_added_delay > worst_added {
                worst_added = st.avg_added_delay;
                worst_name = st.hub_name.clone();
            }
        }
        let is_bn = to_st.avg_added_delay >= 0.25 || to_st.avg_delay >= 7.5;
        if worst_added >= 0.28 {
            let msg = format!("Passes delay hotspot {} (+{:.2}m avg added)", worst_name, worst_added);
            if !warnings.contains(&msg) {
                warnings.push(msg);
            }
        }

        let alight_coord = trip
            .stop_coords
            .get(cur_alight)
            .copied()
            .unwrap_or((to_st.lat, to_st.lon));

        let (live_upstream_delay_min, live_upstream_station) =
            match live.latest_upstream_delay(tt, cur_trip_idx, cur_board) {
                Some((d, st)) => (Some(d), Some(st)),
                None => (None, None),
            };
        let live_dep_d = dep_fc
            .map(|f| f.raw_delay_min)
            .or_else(|| live.stop_dep_delay_at(tt, cur_trip_idx, cur_board));
        let live_arr_spec = live.stop_specific_arr_delay_at(tt, cur_trip_idx, cur_alight);
        let live_dep_spec = live.stop_specific_dep_delay_at(tt, cur_trip_idx, cur_board);
        let live_arr_is_non_specific_prop = live_d.is_some() && live_arr_spec.is_none();
        let live_dep_is_non_specific_prop = live_dep_d.is_some() && live_dep_spec.is_none();
        let is_sim_leg = live
            .by_trip_idx
            .get(&cur_trip_idx)
            .is_some_and(|l| l.is_simulated)
            || sim_ov_leg.is_some();
        let (is_ml_forecast, is_telemetry_missing) = if is_sim_leg || live_can {
            (false, false)
        } else if let Some(snap) = rtrp_ref {
            let arr_ev = snap
                .lookup_trip_stop(
                    &trip.internal_id,
                    &trip.raw_trip_id,
                    cur_alight as u16,
                    Some(false),
                )
                .filter(|ev| {
                    !live.rtrp_event_contradicts_for_event(
                        tt,
                        ev,
                        live_arr_spec,
                        trip.arr_mins[cur_alight],
                    )
                });
            let dep_ev = snap
                .lookup_trip_stop(
                    &trip.internal_id,
                    &trip.raw_trip_id,
                    cur_board as u16,
                    Some(true),
                )
                .filter(|ev| {
                    !live.rtrp_event_contradicts_for_event(
                        tt,
                        ev,
                        live_dep_spec,
                        trip.dep_mins[cur_board],
                    )
                });
            let tm = arr_ev.is_some_and(|ev| ev.is_telemetry_missing())
                || dep_ev.is_some_and(|ev| ev.is_telemetry_missing());
            let has_rtrp = arr_ev.is_some() || dep_ev.is_some();
            (has_rtrp && !tm, tm)
        } else {
            (false, false)
        };

        let (terminus_name, intermediate_stops_count, total_stops, dep_track, arr_track) =
            leg_db_parity_meta(tt, trip, cur_board, cur_alight);
        legs.push(LegInfo {
            trip_id: trip.internal_id.clone(),
            raw_trip_id: trip.raw_trip_id.clone(),
            route_short: if trip.route_short.is_empty() {
                trip.train_cat.clone()
            } else {
                trip.route_short.clone()
            },
            train_cat: trip.train_cat.clone(),
            is_long_distance: trip.is_long_distance,
            from_id: from_st.gtfs_id.clone(),
            from_name: from_st.name.clone(),
            to_id: to_st.gtfs_id.clone(),
            to_name: to_st.name.clone(),
            terminus_name,
            intermediate_stops_count,
            total_stops,
            dep_track,
            arr_track,
            dep_min,
            arr_min,
            live_delay_min: live_d,
            live_dep_delay_min: live_dep_d,
            live_dep_sigma_min: dep_fc.map(|f| (f.sigma_dep_min * 10.0).round() / 10.0),
            live_upstream_delay_min,
            live_upstream_station,
            is_ml_forecast,
            is_telemetry_missing,
            live_canceled: live_can,
            is_delayed_earlier_catch: cur_leg_is_delayed_earlier,
            expected_dep_delay_min: (exp_dep_raw.max(0.0) * 10.0).round() / 10.0,
            expected_arr_delay_min: (mean_d * 10.0).round() / 10.0,
            p_delay_gt5: (p_gt5 * 1000.0).round() / 1000.0,
            p_delay_gt15: (p_gt15 * 1000.0).round() / 1000.0,
            p_cancel: (dist.p_cancel as f64 * 10000.0).round() / 10000.0,
            arr_delay_pmf: dist.pmf.iter().map(|&x| (x * 10000.0).round() / 10000.0).collect(),
            to_bottleneck_added_delay: to_st.avg_added_delay,
            to_station_rho: to_st.rho,
            is_bottleneck_hub: is_bn,
        });
        leg_dists.push(dist.clone());
        leg_meta.push(InternalLegMeta {
            trip_idx: cur_trip_idx,
            board_leg: cur_board as u16,
            alight_leg: cur_alight as u16,
            dep_forecast: dep_fc,
            arr_sigma_min,
            recoverable_dwell_min,
            live_arr_is_non_specific_prop,
            live_dep_is_non_specific_prop,
        });

        if is_dest[to_stop as usize] {
            break;
        }
        if cur_round == 0 {
            return None;
        }

        let eff_arr = arr_min + live_d.unwrap_or(0).max(0);

        let next_round = cur_round - 1;
        let has_fps = !tt.footpaths[to_stop as usize].is_empty();
        let ap_next = &alight_profiles[next_round][to_stop as usize];
        let min_tr_self = discovery_walk_min(tt, to_stop, to_stop, params);
        let sched_cand: Option<(&ProfileEntry, u32, i32)> = if !ap_next.is_empty() {
            lookup_alight_profile(ap_next, eff_arr).map(|ae| (&ae.entry, ae.board_stop, ae.walk_min))
        } else {
            let prof = &stop_profiles[next_round][to_stop as usize];
            lookup_profile(prof, eff_arr + min_tr_self).map(|e| (e, to_stop, min_tr_self))
        };

        let mut chosen_next: Option<(&ProfileEntry, u32)> = sched_cand.map(|(e, bs, _)| (e, bs));
        let mut best_plan_ent = sched_cand.map(|(e, _, _)| e.entropic_arr).unwrap_or(1e12);
        let mut best_plan_sota = sched_cand.map(|(e, _, _)| e.sota_prob).unwrap_or(0.0);

        if params.mode != TicketMode::Sparpreis {
            let fb_ent_plan = sched_cand
                .map(|(e, _, _)| e.entropic_arr)
                .unwrap_or(eff_arr as f64 + 360.0);
            let fb_sota_plan = sched_cand.map(|(e, _, _)| e.sota_prob).unwrap_or(0.0);

            if has_fps {
                if let Some(ap_live) = alight_live_entries
                    .get(next_round)
                    .and_then(|v| v.get(to_stop as usize))
                {
                    let st = ap_live.partition_point(|al| al.upper_catch_arr < eff_arr);
                    for al in &ap_live[st..] {
                        let t_ready = eff_arr + al.disc_walk_min;
                        if al.ld.sched_dep_min < t_ready && al.ld.entry.trip_idx != cur_trip_idx {
                            let p_catch = analytical_dep_catch_prob(
                                t_ready as f64,
                                al.ld.sched_dep_min,
                                al.ld.mean_dep_delay_min,
                                al.ld.dep_sigma_min,
                            );
                            if p_catch <= 0.05 {
                                continue;
                            }
                            let p_miss = 1.0 - p_catch;
                            let hassle = params.miss_penalty_min * 4.0 * p_miss * p_catch;
                            let cand_ent = entropic_combine_two(
                                p_catch,
                                al.ld.entry.entropic_arr,
                                p_miss,
                                fb_ent_plan,
                                dp_theta,
                            ) + hassle;
                            let cand_sota = p_catch * al.ld.entry.sota_prob + p_miss * fb_sota_plan;
                            if chosen_next.is_none()
                                || is_better_stage2(cand_ent, cand_sota, best_plan_ent, best_plan_sota, deadline_mode, 0.0)
                            {
                                best_plan_ent = cand_ent;
                                best_plan_sota = cand_sota;
                                chosen_next = Some((&al.ld.entry, al.board_stop));
                            }
                        }
                    }
                }
            } else if let Some(sp_live) = live_dep_entries
                .get(next_round)
                .and_then(|v| v.get(to_stop as usize))
            {
                let t_ready = eff_arr + min_tr_self;
                let st = sp_live.partition_point(|ld| ld.upper_catch_min < t_ready);
                for ld in &sp_live[st..] {
                    if ld.sched_dep_min < t_ready && ld.entry.trip_idx != cur_trip_idx {
                        let p_catch = analytical_dep_catch_prob(
                            t_ready as f64,
                            ld.sched_dep_min,
                            ld.mean_dep_delay_min,
                            ld.dep_sigma_min,
                        );
                        if p_catch <= 0.05 {
                            continue;
                        }
                        let p_miss = 1.0 - p_catch;
                        let hassle = params.miss_penalty_min * 4.0 * p_miss * p_catch;
                        let cand_ent = entropic_combine_two(
                            p_catch,
                            ld.entry.entropic_arr,
                            p_miss,
                            fb_ent_plan,
                            dp_theta,
                        ) + hassle;
                        let cand_sota = p_catch * ld.entry.sota_prob + p_miss * fb_sota_plan;
                        if chosen_next.is_none()
                            || is_better_stage2(cand_ent, cand_sota, best_plan_ent, best_plan_sota, deadline_mode, 0.0)
                        {
                            best_plan_ent = cand_ent;
                            best_plan_sota = cand_sota;
                            chosen_next = Some((&ld.entry, to_stop));
                        }
                    }
                }
            }
        }

        let (next_entry, board_stop) = chosen_next?;

        let next_trip = &tt.trips[next_entry.trip_idx as usize];
        let next_dep = next_trip.dep_mins[next_entry.board_leg as usize];
        let board_st = &tt.stations[board_stop as usize];
        if board_stop != to_stop {
            if is_dest[board_stop as usize] {
                return None;
            }
            if board_st.hub_id != to_st.hub_id {
                if visited_hubs.contains(&board_st.hub_id) {
                    return None;
                }
                visited_hubs.insert(board_st.hub_id);
            }
        }
        let board_coord = next_trip
            .stop_coords
            .get(next_entry.board_leg as usize)
            .copied()
            .unwrap_or((board_st.lat, board_st.lon));

        let alight_child_id = trip
            .stop_child_ids
            .get(cur_alight)
            .cloned()
            .unwrap_or_default();
        let board_child_id = next_trip
            .stop_child_ids
            .get(next_entry.board_leg as usize)
            .cloned()
            .unwrap_or_default();
        let (mut min_tr, default_walk, mut floor_walk, is_user_override, walk_note, override_key) =
            effective_walk_info(tt, to_stop, board_stop, params);
        let pti = tt.platform_transfer_info(
            to_stop,
            board_stop,
            &alight_child_id,
            &board_child_id,
            &trip.train_cat,
            &next_trip.train_cat,
            default_walk,
        );
        if !is_user_override {
            if let Some(rw) = pti.relaxed_walk_min {
                min_tr = match params.walk_pace {
                    WalkPace::Fast => rw.min(min_tr),
                    WalkPace::Normal => {
                        if params.walk_offset_min <= 0 {
                            rw.min(min_tr)
                        } else {
                            (rw + params.walk_offset_min).min(min_tr)
                        }
                    }
                    WalkPace::Relaxed3 => (rw + 3).min(min_tr),
                    WalkPace::Relaxed5 => (rw + 5).min(min_tr),
                };
            }
            if let Some(rf) = pti.relaxed_floor_min {
                floor_walk = floor_walk.min(rf);
            }
        }
        let (w_min_b, _w_mode_b, w_max_b) = crate::montecarlo::walk_triangular_params_with_platform(
            min_tr,
            floor_walk,
            is_user_override,
            params.walk_pace,
            to_stop == board_stop,
            alight_coord,
            board_coord,
            pti.is_same_platform,
            pti.is_same_island,
        );

        let next_slot = live_dist_slot[next_entry.trip_idx as usize];
        let next_dep_fc = if next_slot != u32::MAX {
            live.dep_delay_forecast(tt, next_entry.trip_idx, next_entry.board_leg as usize)
        } else {
            None
        };
        let next_live_dep = if let Some(fc) = next_dep_fc.filter(|f| f.raw_delay_min >= 2) {
            (fc.mean_delay_min - DOOR_HAIRCUT_MIN).max(0.0).round() as i32
        } else {
            credited_live_dep_delay(
                next_dep_fc
                    .map(|f| f.raw_delay_min)
                    .or_else(|| live.stop_dep_delay_at(tt, next_entry.trip_idx, next_entry.board_leg as usize))
                    .unwrap_or(0),
            )
            .round() as i32
        };
        let eff_next_dep = next_dep + next_live_dep;
        let buf = next_dep - arr_min;
        let eff_buf = eff_next_dep - eff_arr;
        let disc_tr = discovery_walk_min(tt, to_stop, board_stop, params).min(min_tr);
        let next_is_actually_delayed =
            next_live_dep > 0 || next_dep_fc.is_some_and(|f| f.raw_delay_min >= 2);
        let next_is_delayed_earlier = next_is_actually_delayed && next_dep < eff_arr + disc_tr;
        let max_catch_delay = (eff_next_dep - arr_min - min_tr).max(0);
        let missed_rshort = if next_trip.route_short.is_empty() {
            next_trip.train_cat.clone()
        } else {
            next_trip.route_short.clone()
        };

        let fb_round = (stop_profiles.len().saturating_sub(1))
            .min(max_transfers.saturating_sub(legs.len()));
        let fb_has_fps = !tt.footpaths[to_stop as usize].is_empty();
        let ap_fb = &alight_profiles[fb_round][to_stop as usize];
        let use_ap_fb = !ap_fb.is_empty();
        let fb_prof = &stop_profiles[fb_round][to_stop as usize];
        let ap_live_fb = alight_live_entries
            .get(fb_round)
            .and_then(|v| v.get(to_stop as usize))
            .map(|v| v.as_slice())
            .unwrap_or(&[]);
        let sp_live_fb = live_dep_entries
            .get(fb_round)
            .and_then(|v| v.get(to_stop as usize))
            .map(|v| v.as_slice())
            .unwrap_or(&[]);
        let self_walk_fb = discovery_walk_min(tt, to_stop, to_stop, params);
        let eff_walk_fb = effective_walk_min(tt, to_stop, to_stop, params);

        let mut catch_prob = 0.0f64;
        // trip_idx -> (ProfileEntry, walk_min, prob_mass, min_delta, sum_p_delta, is_live_fb)
        let mut fallback_map: HashMap<u32, (ProfileEntry, i32, f64, i32, f64, bool)> = HashMap::new();
        for b in 0..NUM_BINS {
            let p = dist.pmf[b] as f64;
            if p <= 1e-6 {
                continue;
            }
            let delta = model.meta.bin_centers[b].round() as i32;
            let t_arr_b = arr_min + delta;
            let t_ready_b = (t_arr_b + min_tr) as f64;
            let p_catch_b = if let Some(fc) = next_dep_fc.filter(|f| f.raw_delay_min >= 2) {
                analytical_dep_catch_prob(t_ready_b, next_dep, fc.mean_delay_min, fc.sigma_dep_min)
            } else if t_arr_b + min_tr <= eff_next_dep {
                1.0
            } else {
                0.0
            };
            catch_prob += p * p_catch_b;

            let p_miss_b = p * (1.0 - p_catch_b);
            if p_miss_b > 1e-6 {
                let sched_hit: Option<(&ProfileEntry, i32)> = if use_ap_fb {
                    let idx = ap_fb.partition_point(|ae| ae.latest_arr < t_arr_b);
                    ap_fb[idx..]
                        .iter()
                        .find(|ae| ae.entry.trip_idx != next_entry.trip_idx)
                        .map(|ae| (&ae.entry, ae.walk_min))
                } else {
                    let idx = fb_prof.partition_point(|e| e.dep_min < t_arr_b + self_walk_fb);
                    fb_prof[idx..]
                        .iter()
                        .find(|e| e.trip_idx != next_entry.trip_idx)
                        .map(|e| (e, eff_walk_fb))
                };
                let mut best_hit = sched_hit;
                let mut best_exp = sched_hit.map(|(e, _)| e.expected_arr).unwrap_or(f64::INFINITY);
                let mut best_is_live = false;

                let live_fb_ok = params.mode != TicketMode::Sparpreis || t_arr_b + min_tr > next_dep;
                if live_fb_ok {
                    if fb_has_fps {
                        let st = ap_live_fb.partition_point(|al| al.upper_catch_arr < t_arr_b);
                        for al in &ap_live_fb[st..] {
                            if al.sched_latest_arr < t_arr_b
                                && al.ld.entry.trip_idx != next_entry.trip_idx
                                && al.ld.entry.trip_idx != cur_trip_idx
                            {
                                let pc = analytical_dep_catch_prob(
                                    (t_arr_b + al.disc_walk_min) as f64,
                                    al.ld.sched_dep_min,
                                    al.ld.mean_dep_delay_min,
                                    al.ld.dep_sigma_min,
                                );
                                if pc > 0.25 && al.ld.entry.expected_arr < best_exp {
                                    best_exp = al.ld.entry.expected_arr;
                                    best_hit = Some((&al.ld.entry, al.walk_min));
                                    best_is_live = true;
                                }
                            }
                        }
                    } else {
                        let t_req = t_arr_b + self_walk_fb;
                        let st = sp_live_fb.partition_point(|ld| ld.upper_catch_min < t_req);
                        for ld in &sp_live_fb[st..] {
                            if ld.sched_dep_min < t_req
                                && ld.entry.trip_idx != next_entry.trip_idx
                                && ld.entry.trip_idx != cur_trip_idx
                            {
                                let pc = analytical_dep_catch_prob(
                                    t_req as f64,
                                    ld.sched_dep_min,
                                    ld.mean_dep_delay_min,
                                    ld.dep_sigma_min,
                                );
                                if pc > 0.25 && ld.entry.expected_arr < best_exp {
                                    best_exp = ld.entry.expected_arr;
                                    best_hit = Some((&ld.entry, eff_walk_fb));
                                    best_is_live = true;
                                }
                            }
                        }
                    }
                }

                if let Some((fb, fb_w)) = best_hit {
                    fallback_map
                        .entry(fb.trip_idx)
                        .and_modify(|e| {
                            e.2 += p_miss_b;
                            if delta < e.3 {
                                e.3 = delta;
                            }
                            e.4 += p_miss_b * (delta as f64);
                        })
                        .or_insert((fb.clone(), fb_w, p_miss_b, delta, p_miss_b * (delta as f64), best_is_live));
                }
            }
        }
        if fallback_map.is_empty() {
            let after_miss_arr = (eff_next_dep - min_tr + 1).max(arr_min + 1);
            let fb_hit = if use_ap_fb {
                let idx = ap_fb.partition_point(|ae| ae.latest_arr < after_miss_arr);
                ap_fb[idx..]
                    .iter()
                    .find(|ae| ae.entry.trip_idx != next_entry.trip_idx)
                    .map(|ae| (&ae.entry, ae.walk_min))
            } else {
                let idx = fb_prof.partition_point(|e| e.dep_min < eff_next_dep + 1);
                fb_prof[idx..]
                    .iter()
                    .find(|e| e.trip_idx != next_entry.trip_idx)
                    .map(|e| (e, eff_walk_fb))
            };
            if let Some((fb, fb_w)) = fb_hit {
                let d0 = if next_is_delayed_earlier {
                    0
                } else {
                    (eff_next_dep - arr_min - min_tr + 1).max(1)
                };
                let p0 = (1.0 - catch_prob).max(0.0);
                fallback_map.insert(fb.trip_idx, (fb.clone(), fb_w, p0, d0, p0 * (d0 as f64), false));
            }
        }

        let mut fallbacks: Vec<FallbackOption> = fallback_map
            .into_iter()
            .filter(|&(tid, _)| tid != next_entry.trip_idx)
            .map(|(tid, (fb_entry, fb_w, fprob, min_d, sum_pd, _is_live_fb))| {
                let ft = &tt.trips[tid as usize];
                let rshort = if ft.route_short.is_empty() {
                    ft.train_cat.clone()
                } else {
                    ft.route_short.clone()
                };
                let fdep = fb_entry.dep_min;
                let fearr = fb_entry.expected_arr;
                let fb_slot = live_dist_slot[tid as usize];
                let fb_dep_fc = if fb_slot != u32::MAX {
                    live.dep_delay_forecast(tt, tid, fb_entry.board_leg as usize)
                } else {
                    None
                };
                let fb_raw_dep = fb_dep_fc.map(|f| f.raw_delay_min).filter(|&d| d > 0);
                let fb_eff_dep = fdep
                    + fb_dep_fc
                        .filter(|f| f.raw_delay_min >= 2)
                        .map(|f| (f.mean_delay_min - DOOR_HAIRCUT_MIN).max(0.0).round() as i32)
                        .unwrap_or(0);
                let fallback_legs = trace_fallback_legs(
                    tt,
                    live,
                    live_dist_slot,
                    live_dist_vec,
                    stop_profiles,
                    alight_profiles,
                    live_dep_entries,
                    alight_live_entries,
                    fb_round,
                    &fb_entry,
                    is_dest,
                    params,
                );
                let fb_is_delayed_earlier = fdep < eff_arr + fb_w;
                let is_rec_fb = next_is_delayed_earlier && !fb_is_delayed_earlier && min_d <= max_catch_delay;
                let min_req_d = if next_is_delayed_earlier || fb_is_delayed_earlier {
                    min_d.max(0)
                } else {
                    min_d.max((eff_next_dep - arr_min - min_tr + 1).max(1))
                };
                let avg_d = if fprob > 1e-6 {
                    (sum_pd / fprob).round() as i32
                } else {
                    min_req_d
                };
                let fb_sched_arr = fallback_legs
                    .last()
                    .map(|l| l.arr_min)
                    .unwrap_or(fb_entry.sched_arr);
                FallbackOption {
                    trigger_label: format!(
                        "If {} {:02}:{:02} missed at {}",
                        missed_rshort,
                        (next_dep / 60) % 24,
                        next_dep % 60,
                        to_st.hub_name
                    ),
                    next_trip_id: ft.internal_id.clone(),
                    next_route_short: rshort,
                    next_dep_min: fdep,
                    next_live_dep_delay_min: fb_raw_dep,
                    next_eff_dep_min: fb_eff_dep,
                    wait_added_min: fb_eff_dep - eff_next_dep,
                    scheduled_final_arr_min: fb_sched_arr,
                    expected_final_arr_min: (fearr * 10.0).round() / 10.0,
                    expected_added_delay_min: ((fearr - next_entry.expected_arr).max(0.0) * 10.0).round() / 10.0,
                    trigger_prob: (fprob * 1000.0).round() / 1000.0,
                    joint_prob: (fprob * 1000.0).round() / 1000.0,
                    min_trigger_delay_min: min_req_d,
                    max_trigger_delay_min: (fb_eff_dep - fb_w - arr_min).max(min_req_d),
                    catch_prob: 1.0,
                    expected_trigger_arr_min: (arr_min + avg_d.max(min_req_d))
                        .min((fb_eff_dep - fb_w).max(arr_min + min_req_d)),
                    missed_route_short: missed_rshort.clone(),
                    missed_dep_min: next_dep,
                    walk_min: fb_w,
                    is_delayed_earlier_catch: fb_is_delayed_earlier,
                    is_recovery_fallback: is_rec_fb,
                    is_crowded_fallback: ft.is_long_distance
                        && next_trip.is_long_distance
                        && (next_live_dep >= 30
                            || next_slot != u32::MAX
                                && live_board_can[next_slot as usize]
                                    .get(next_entry.board_leg as usize)
                                    .is_some_and(|x| x.1))
                        && (5..=75).contains(&(fdep - next_dep)),
                    fallback_legs,
                }
            })
            .collect();
        fallbacks.sort_by(|a, b| {
            (a.next_eff_dep_min - a.walk_min)
                .cmp(&(b.next_eff_dep_min - b.walk_min))
                .then_with(|| a.next_eff_dep_min.cmp(&b.next_eff_dep_min))
                .then_with(|| a.next_trip_id.cmp(&b.next_trip_id))
        });

        let hub_station_key = to_st.station_key.clone();
        let next_corridor_dep_gap_min = next_trip
            .next_corridor_dep_gap_mins
            .get(next_entry.board_leg as usize)
            .copied()
            .unwrap_or(0);
        let hold_pol_opt = tt.systemanschluss_cfg.evaluate_hold(
            hub_station_key.as_deref(),
            next_trip.is_long_distance,
            next_dep,
            next_corridor_dep_gap_min,
        );
        let is_tier1_systemanschluss = hub_station_key
            .as_deref()
            .is_some_and(|k| tt.systemanschluss_cfg.tier1_station_keys.contains(k));
        let (hold_policy_label, likely_hold_max_min) = match hold_pol_opt {
            Some(pol) if pol.label.is_some() && pol.max_hold_min >= 5.0 && !next_is_delayed_earlier => {
                let mx = pol.max_hold_min.round() as i32;
                (pol.label.clone(), Some(mx))
            }
            _ => (None, None),
        };

        let is_cross_zone = to_stop != board_stop;
        let fp_opt = if is_cross_zone {
            tt.find_footpath(to_stop, board_stop)
        } else {
            None
        };
        let hub_display = if to_st.hub_id == board_st.hub_id {
            to_st.hub_name.clone()
        } else if let Some(hl) = fp_opt.and_then(|fp| fp.hub_label.as_ref()) {
            hl.clone()
        } else {
            format!("{} → {}", to_st.hub_name, board_st.hub_name)
        };
        let from_zone = fp_opt
            .and_then(|fp| fp.from_label.clone())
            .or_else(|| to_st.zone_label.clone())
            .or_else(|| {
                if is_cross_zone && to_st.hub_id == board_st.hub_id {
                    Some("main".to_string())
                } else {
                    None
                }
            });
        let to_zone = fp_opt
            .and_then(|fp| fp.to_label.clone())
            .or_else(|| board_st.zone_label.clone())
            .or_else(|| {
                if is_cross_zone && to_st.hub_id == board_st.hub_id {
                    Some("main".to_string())
                } else {
                    None
                }
            });

        transfer_nodes.push(TransferNode {
            station_id: to_st.gtfs_id.clone(),
            station_name: hub_display.clone(),
            from_station_id: to_st.gtfs_id.clone(),
            from_station_name: to_st.name.clone(),
            to_station_id: board_st.gtfs_id.clone(),
            to_station_name: board_st.name.clone(),
            from_zone,
            to_zone,
            hub_name: hub_display,
            override_key,
            scheduled_buffer_min: buf,
            effective_buffer_min: eff_buf,
            min_transfer_min: min_tr,
            default_walk_min: default_walk,
            floor_walk_min: floor_walk,
            walk_min_bound: (w_min_b * 10.0).round() / 10.0,
            walk_max_bound: (w_max_b * 10.0).round() / 10.0,
            is_user_override,
            is_cross_zone,
            is_delayed_earlier_catch: next_is_delayed_earlier,
            recovery_miss_prob: 0.0,
            walk_note,
            max_catch_delay_min: max_catch_delay,
            catch_prob: (catch_prob * 1000.0).round() / 1000.0,
            platform_match_kind: pti.match_kind,
            platform_walk_label: pti.walk_label,
            hold_policy_label,
            likely_hold_max_min,
            is_tier1_systemanschluss,
            fallbacks,
            alight_stop_idx: to_stop,
            board_stop_idx: board_stop,
            alight_coord,
            board_coord,
            alight_child_id,
            board_child_id,
            next_corridor_dep_gap_min,
            next_is_long_distance: next_trip.is_long_distance,
            next_dep_min: next_dep,
            p_platform_swap: pti.p_swap,
            is_same_platform: pti.is_same_platform,
            is_same_island: pti.is_same_island,
            hub_station_key,
        });

        cur_trip_idx = next_entry.trip_idx;
        cur_board = next_entry.board_leg as usize;
        cur_alight = next_entry.alight_leg as usize;
        cur_round = next_round;
        cur_leg_is_delayed_earlier = next_is_delayed_earlier;
    }

    if legs.is_empty() {
        return None;
    }
    let dep0 = legs[0].dep_min;
    let arr_last = legs.last().unwrap().arr_min;

    // Origin cancellation fallback (checks both same sub-hub and footpath-linked sibling sub-hubs)
    let mut origin_cancel_fallbacks = Vec::new();
    let orig_round = stop_profiles.len().saturating_sub(1);
    let fb_orig = lookup_origin_cancel_fallback(
        tt,
        &stop_profiles[orig_round],
        origin_stop,
        dep0,
        Some(first_trip_idx),
        params,
    );
    if let Some(fb) = fb_orig {
        if fb.trip_idx != first_trip_idx {
            let ft = &tt.trips[fb.trip_idx as usize];
            let fallback_legs = trace_fallback_legs(
                tt,
                live,
                live_dist_slot,
                live_dist_vec,
                stop_profiles,
                alight_profiles,
                live_dep_entries,
                alight_live_entries,
                orig_round,
                fb,
                is_dest,
                params,
            );
            let ocf_sched_arr = fallback_legs
                .last()
                .map(|l| l.arr_min)
                .unwrap_or(fb.sched_arr);
            origin_cancel_fallbacks.push(FallbackOption {
                trigger_label: format!("If {} canceled at origin", legs[0].route_short),
                next_trip_id: ft.internal_id.clone(),
                next_route_short: if ft.route_short.is_empty() {
                    ft.train_cat.clone()
                } else {
                    ft.route_short.clone()
                },
                next_dep_min: fb.dep_min,
                next_live_dep_delay_min: None,
                next_eff_dep_min: fb.dep_min,
                wait_added_min: (fb.dep_min - dep0).max(0),
                scheduled_final_arr_min: ocf_sched_arr,
                expected_final_arr_min: (fb.expected_arr * 10.0).round() / 10.0,
                expected_added_delay_min: ((fb.expected_arr - arr_last as f64).max(0.0) * 10.0).round() / 10.0,
                trigger_prob: legs[0].p_cancel,
                joint_prob: legs[0].p_cancel,
                min_trigger_delay_min: 0,
                max_trigger_delay_min: 999,
                catch_prob: 1.0,
                expected_trigger_arr_min: dep0,
                missed_route_short: legs[0].route_short.clone(),
                missed_dep_min: dep0,
                walk_min: 0,
                is_delayed_earlier_catch: false,
                is_recovery_fallback: false,
                is_crowded_fallback: ft.is_long_distance
                    && legs[0].is_long_distance
                    && (5..=75).contains(&(fb.dep_min - dep0)),
                fallback_legs,
            });
        }
    }

    let in_veh_min: i32 = legs.iter().map(|l| (l.arr_min - l.dep_min).max(0)).sum();
    let sched_wait_min = (arr_last - dep0 - in_veh_min).max(0);
    let has_delayed_earlier_catch = legs.iter().any(|l| l.is_delayed_earlier_catch);
    let last_leg = legs.last().unwrap();
    let last_shift = last_leg
        .live_delay_min
        .or_else(|| {
            if last_leg.is_delayed_earlier_catch {
                last_leg.live_dep_delay_min
            } else {
                None
            }
        })
        .unwrap_or(0)
        .max(0);
    let effective_dep_min = dep0;
    let effective_arr_min = arr_last + last_shift;
    let effective_duration_min = (effective_arr_min - effective_dep_min).max(in_veh_min);
    let effective_wait_min = (effective_duration_min - in_veh_min).max(0);
    let id = format!("{}@{}", legs[0].trip_id, dep0);
    Some(ResilientItinerary {
        id,
        dep_min: dep0,
        scheduled_arr_min: arr_last,
        scheduled_duration_min: arr_last - dep0,
        scheduled_wait_min: sched_wait_min,
        has_delayed_earlier_catch,
        effective_dep_min,
        effective_arr_min,
        effective_duration_min,
        effective_wait_min,
        transfers: legs.len() - 1,
        legs,
        transfer_nodes,
        origin_cancel_fallbacks,
        bottleneck_warnings: warnings,
        is_canceled: false,
        canceled_reason: None,
        metrics: McMetrics::default(),
        score: 0.0,
        internal_leg_dists: leg_dists,
        internal_leg_meta: leg_meta,
        internal_dur_samples: Vec::new(),
    })
}

/// Fast recovery pass for scheduled connections affected by live GTFS-RT cancellations (`CANCELED`)
/// or partial stop-level skips (`SKIPPED` / Teilausfall). Strictly excluded from `best_*_id`,
/// Pareto filtering, and fallback cascades so canceled rows only surface dimmed to the traveler.
#[allow(clippy::too_many_arguments)]
fn recover_canceled_itineraries(
    tt: &DayTimetable,
    model: &DelayModel,
    live: &LiveOverlay,
    kept_trips: &[u32],
    in_corridor: &[bool],
    is_origin: &[bool],
    is_dest: &[bool],
    stop_profiles: &[Vec<Vec<ProfileEntry>>],
    alight_profiles: &[Vec<Vec<AlightEntry>>],
    params: &QueryParams,
    max_transfers: usize,
    fastest_exp: f64,
    non_canceled: &[ResilientItinerary],
) -> Vec<ResilientItinerary> {
    let disrupted_trips: Vec<u32> = kept_trips
        .iter()
        .copied()
        .filter(|&t_idx| {
            let trip = &tt.trips[t_idx as usize];
            if trip.service_day_offset != 0 {
                return false;
            }
            let Some(st_live) = live.by_trip_idx.get(&t_idx) else {
                return false;
            };
            if st_live.is_simulated {
                return false;
            }
            if !st_live.canceled && st_live.skipped_stops.is_empty() {
                return false;
            }
            trip.stop_indices
                .iter()
                .any(|&si| in_corridor.get(si as usize).copied().unwrap_or(false))
        })
        .collect();

    if disrupted_trips.is_empty() {
        return Vec::new();
    }

    let non_canceled_sigs: HashSet<String> = non_canceled
        .iter()
        .map(|it| {
            it.legs
                .iter()
                .map(|l| format!("{}@{}", l.trip_id, l.dep_min))
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect();
    let mut non_canceled_leg_max_arr: HashMap<(String, i32), i32> = HashMap::new();
    for it in non_canceled {
        for l in &it.legs {
            non_canceled_leg_max_arr
                .entry((l.trip_id.clone(), l.dep_min))
                .and_modify(|m| {
                    if l.arr_min > *m {
                        *m = l.arr_min;
                    }
                })
                .or_insert(l.arr_min);
        }
    }

    // Index non-canceled Leg-0 origin prefixes by alight hub_id for Leg-1+ canceled connections.
    let mut prefix_by_hub: HashMap<u32, Vec<(i32, i32, u32, usize, usize)>> = HashMap::new();
    if max_transfers >= 1 {
        for &t_idx in kept_trips {
            let trip = &tt.trips[t_idx as usize];
            if trip.service_day_offset != 0 {
                continue;
            }
            if live.by_trip_idx.get(&t_idx).is_some_and(|l| l.canceled) {
                continue;
            }
            let n_st = trip.stop_indices.len();
            for b in 0..n_st {
                let s_b = trip.stop_indices[b] as usize;
                if !is_origin.get(s_b).copied().unwrap_or(false) {
                    continue;
                }
                let dep0 = trip.dep_mins[b];
                if dep0 < params.min_dep_min || dep0 > params.max_dep_min {
                    continue;
                }
                if live.is_stop_skipped(tt, t_idx, b) {
                    continue;
                }
                let b_hub = tt.stations[s_b].hub_id;
                for a in (b + 1)..n_st {
                    let s_a = trip.stop_indices[a] as usize;
                    if !in_corridor.get(s_a).copied().unwrap_or(false) {
                        continue;
                    }
                    if live.is_stop_skipped(tt, t_idx, a) {
                        continue;
                    }
                    let a_hub = tt.stations[s_a].hub_id;
                    if a_hub == b_hub {
                        continue;
                    }
                    prefix_by_hub.entry(a_hub).or_default().push((
                        trip.arr_mins[a],
                        dep0,
                        t_idx,
                        b,
                        a,
                    ));
                }
            }
        }
    }

    let leg_hub_check_and_mark = |seen_hubs: &mut HashSet<u32>,
                                  prev_alight_hub: Option<u32>,
                                  trip: &Trip,
                                  b_leg: usize,
                                  a_leg: usize|
     -> bool {
        if a_leg <= b_leg || a_leg >= trip.stop_indices.len() {
            return false;
        }
        let b_hub = tt.stations[trip.stop_indices[b_leg] as usize].hub_id;
        if let Some(prev_h) = prev_alight_hub {
            if b_hub != prev_h && seen_hubs.contains(&b_hub) {
                return false;
            }
        }
        let mut prev_stop_hub = b_hub;
        let mut leg_entered_hubs: HashSet<u32> = HashSet::new();
        for k in (b_leg + 1)..=a_leg {
            let h = tt.stations[trip.stop_indices[k] as usize].hub_id;
            if h != prev_stop_hub {
                if h == b_hub || seen_hubs.contains(&h) || !leg_entered_hubs.insert(h) {
                    return false;
                }
                prev_stop_hub = h;
            } else if k == a_leg && h == b_hub {
                return false;
            }
        }
        seen_hubs.insert(b_hub);
        seen_hubs.extend(leg_entered_hubs);
        true
    };

    // Helper: greedily trace non-canceled onward legs from `start_stop` after `ready_base`
    let trace_onward_sched = |start_stop: u32,
                              arr_in: i32,
                              rem_cap: usize,
                              visited_hubs: &HashSet<u32>|
     -> Option<Vec<(u32, usize, usize)>> {
        let mut out = Vec::new();
        let mut cur_stop = start_stop;
        let mut cur_arr = arr_in;
        let mut round = stop_profiles.len().saturating_sub(1).min(rem_cap);
        let mut seen_hubs = visited_hubs.clone();
        for _ in 0..=rem_cap {
            let has_fps = !tt.footpaths[cur_stop as usize].is_empty();
            let ap = &alight_profiles[round][cur_stop as usize];
            let next_opt = if !ap.is_empty() {
                lookup_alight_profile(ap, cur_arr).map(|ae| &ae.entry)
            } else {
                let w_self = discovery_walk_min(tt, cur_stop, cur_stop, params);
                lookup_profile(&stop_profiles[round][cur_stop as usize], cur_arr + w_self)
            };
            let entry = next_opt?;
            let nt = &tt.trips[entry.trip_idx as usize];
            let b_leg = entry.board_leg as usize;
            let a_leg = entry.alight_leg as usize;
            if a_leg <= b_leg || a_leg >= nt.stop_indices.len() {
                return None;
            }
            let b_stop = nt.stop_indices[b_leg];
            let a_stop = nt.stop_indices[a_leg];
            let cur_hub = tt.stations[cur_stop as usize].hub_id;
            let b_hub = tt.stations[b_stop as usize].hub_id;
            if has_fps && b_stop != cur_stop && b_hub != cur_hub && seen_hubs.contains(&b_hub) {
                return None;
            }
            if !leg_hub_check_and_mark(&mut seen_hubs, Some(cur_hub), nt, b_leg, a_leg) {
                return None;
            }
            out.push((entry.trip_idx, b_leg, a_leg));
            if is_dest.get(a_stop as usize).copied().unwrap_or(false) {
                return Some(out);
            }
            if round == 0 {
                return None;
            }
            cur_stop = a_stop;
            cur_arr = nt.arr_mins[a_leg];
            round -= 1;
        }
        None
    };

    let build_from_segs = |segs: &[(u32, usize, usize)]| -> Option<(ResilientItinerary, u32, i32)> {
        if segs.is_empty() || segs.len() - 1 > max_transfers {
            return None;
        }
        // Reject any itinerary that revisits a previously visited or passed-through hub
        // (excluding consecutive boarding-hub stations at the start of a leg).
        let mut path_hubs: HashSet<u32> = HashSet::new();
        let mut prev_alight_hub: Option<u32> = None;
        for &(t_idx, b, a) in segs {
            let trip = &tt.trips[t_idx as usize];
            if !leg_hub_check_and_mark(&mut path_hubs, prev_alight_hub, trip, b, a) {
                return None;
            }
            prev_alight_hub = Some(tt.stations[trip.stop_indices[a] as usize].hub_id);
        }

        let dep0_chk = tt.trips[segs[0].0 as usize].dep_mins[segs[0].1];
        let (last_tid, _lb, la) = *segs.last()?;
        let arr_last_chk = tt.trips[last_tid as usize].arr_mins[la];
        let n_tr_chk = segs.len() - 1;
        if non_canceled.iter().any(|nc| {
            nc.dep_min >= dep0_chk && nc.scheduled_arr_min <= arr_last_chk && nc.transfers <= n_tr_chk
        }) {
            return None;
        }

        let mut legs: Vec<LegInfo> = Vec::with_capacity(segs.len());
        let mut transfer_nodes: Vec<TransferNode> = Vec::with_capacity(segs.len().saturating_sub(1));
        let mut reason: Option<String> = None;
        let mut first_can_tid = segs[0].0;
        let mut first_can_dep = 0i32;

        for (li, &(t_idx, b, a)) in segs.iter().enumerate() {
            let trip = &tt.trips[t_idx as usize];
            let from_stop = trip.stop_indices[b];
            let to_stop = trip.stop_indices[a];
            let from_st = &tt.stations[from_stop as usize];
            let to_st = &tt.stations[to_stop as usize];
            let dep_min = trip.dep_mins[b];
            let arr_min = trip.arr_mins[a];
            let rshort = if trip.route_short.is_empty() {
                trip.train_cat.clone()
            } else {
                trip.route_short.clone()
            };
            let trip_can = live.by_trip_idx.get(&t_idx).is_some_and(|l| l.canceled);
            let b_skip = live.is_stop_skipped(tt, t_idx, b);
            let a_skip = live.is_stop_skipped(tt, t_idx, a);
            let leg_can = trip_can || b_skip || a_skip;
            if leg_can
                && !trip_can
                && !b_skip
                && non_canceled_leg_max_arr
                    .get(&(trip.internal_id.clone(), dep_min))
                    .is_some_and(|&max_arr| max_arr > arr_min)
            {
                return None;
            }
            if leg_can && reason.is_none() {
                first_can_tid = t_idx;
                first_can_dep = dep_min;
                reason = Some(if trip_can {
                    format!("{} canceled", rshort)
                } else if b_skip && a_skip {
                    format!("{} skips {} & {}", rshort, from_st.hub_name, to_st.hub_name)
                } else if b_skip {
                    format!("{} skips {}", rshort, from_st.hub_name)
                } else {
                    format!("{} skips {}", rshort, to_st.hub_name)
                });
            }
            let live_d = if leg_can {
                None
            } else {
                live.stop_arr_delay_at(tt, t_idx, a)
            };
            let live_dep_d = if leg_can {
                None
            } else {
                live.stop_dep_delay_at(tt, t_idx, b)
            };
            let (eff_dist, _, _) = live.effective_dist(model, tt, t_idx, a, &trip.dists[a]);
            let (board_dist, _, _) = live.effective_dist(model, tt, t_idx, b, &trip.dists[b]);
            let p_cancel = if leg_can {
                1.0
            } else {
                (eff_dist.p_cancel as f64 * 10000.0).round() / 10000.0
            };
            let (exp_dep_min, exp_arr_min, p_gt5, p_gt15, leg_pmf) = if leg_can {
                (0.0, 0.0, 0.0, 0.0, trip.dists[a].pmf.to_vec())
            } else {
                let mean_a = model.mean_delay(&eff_dist).max(0.0);
                let mean_b = model.mean_delay(&board_dist).max(0.0);
                let exp_d = live
                    .expected_dep_delay_at(model, tt, t_idx, b, mean_b)
                    .max(0.0);
                let pg5: f64 = eff_dist.pmf[4..].iter().map(|&x| x as f64).sum();
                let pg15: f64 = eff_dist.pmf[7..].iter().map(|&x| x as f64).sum();
                (
                    (exp_d * 10.0).round() / 10.0,
                    (mean_a * 10.0).round() / 10.0,
                    (pg5 * 1000.0).round() / 1000.0,
                    (pg15 * 1000.0).round() / 1000.0,
                    eff_dist
                        .pmf
                        .iter()
                        .map(|&x| (x * 10000.0).round() / 10000.0)
                        .collect(),
                )
            };
            let (terminus_name, intermediate_stops_count, total_stops, dep_track, arr_track) =
                leg_db_parity_meta(tt, trip, b, a);
            legs.push(LegInfo {
                trip_id: trip.internal_id.clone(),
                raw_trip_id: trip.raw_trip_id.clone(),
                route_short: rshort,
                train_cat: trip.train_cat.clone(),
                is_long_distance: trip.is_long_distance,
                from_id: from_st.gtfs_id.clone(),
                from_name: from_st.name.clone(),
                to_id: to_st.gtfs_id.clone(),
                to_name: to_st.name.clone(),
                terminus_name,
                intermediate_stops_count,
                total_stops,
                dep_track,
                arr_track,
                dep_min,
                arr_min,
                live_delay_min: live_d,
                live_dep_delay_min: live_dep_d,
                live_dep_sigma_min: None,
                live_upstream_delay_min: None,
                live_upstream_station: None,
                is_ml_forecast: false,
                is_telemetry_missing: false,
                live_canceled: leg_can,
                is_delayed_earlier_catch: false,
                expected_dep_delay_min: exp_dep_min,
                expected_arr_delay_min: exp_arr_min,
                p_delay_gt5: p_gt5,
                p_delay_gt15: p_gt15,
                p_cancel,
                arr_delay_pmf: leg_pmf,
                to_bottleneck_added_delay: to_st.avg_added_delay,
                to_station_rho: to_st.rho,
                is_bottleneck_hub: to_st.avg_added_delay >= 0.25 || to_st.avg_delay >= 7.5,
            });

            if li > 0 {
                let (pt_idx, _pb, pa) = segs[li - 1];
                let prev_trip = &tt.trips[pt_idx as usize];
                let u_stop = prev_trip.stop_indices[pa];
                let v_stop = from_stop;
                let u_st = &tt.stations[u_stop as usize];
                let v_st = from_st;
                let (min_tr, default_walk, floor_walk, is_user_override, walk_note, override_key) =
                    effective_walk_info(tt, u_stop, v_stop, params);
                let buf = dep_min - prev_trip.arr_mins[pa];
                let is_cross_zone = u_stop != v_stop;
                let hub_display = if u_st.hub_id == v_st.hub_id {
                    u_st.hub_name.clone()
                } else {
                    format!("{} → {}", u_st.hub_name, v_st.hub_name)
                };
                transfer_nodes.push(TransferNode {
                    station_id: u_st.gtfs_id.clone(),
                    station_name: hub_display.clone(),
                    from_station_id: u_st.gtfs_id.clone(),
                    from_station_name: u_st.name.clone(),
                    to_station_id: v_st.gtfs_id.clone(),
                    to_station_name: v_st.name.clone(),
                    from_zone: None,
                    to_zone: None,
                    hub_name: hub_display,
                    override_key,
                    scheduled_buffer_min: buf,
                    effective_buffer_min: buf,
                    min_transfer_min: min_tr,
                    default_walk_min: default_walk,
                    floor_walk_min: floor_walk,
                    walk_min_bound: floor_walk as f64,
                    walk_max_bound: min_tr as f64,
                    is_user_override,
                    is_cross_zone,
                    is_delayed_earlier_catch: false,
                    recovery_miss_prob: 0.0,
                    walk_note,
                    max_catch_delay_min: (buf - min_tr).max(0),
                    catch_prob: 0.0,
                    platform_match_kind: None,
                    platform_walk_label: None,
                    hold_policy_label: None,
                    likely_hold_max_min: None,
                    is_tier1_systemanschluss: false,
                    fallbacks: Vec::new(),
                    alight_stop_idx: u_stop,
                    board_stop_idx: v_stop,
                    alight_coord: (u_st.lat, u_st.lon),
                    board_coord: (v_st.lat, v_st.lon),
                    alight_child_id: String::new(),
                    board_child_id: String::new(),
                    next_corridor_dep_gap_min: 0,
                    next_is_long_distance: trip.is_long_distance,
                    next_dep_min: dep_min,
                    p_platform_swap: 0.0,
                    is_same_platform: false,
                    is_same_island: false,
                    hub_station_key: u_st.station_key.clone(),
                });
            }
        }

        let dep0 = legs[0].dep_min;
        let arr_last = legs.last()?.arr_min;
        let sched_dur = (arr_last - dep0).max(1);
        if fastest_exp > 0.0 && (sched_dur as f64) > (fastest_exp * 1.8).max(fastest_exp + 90.0) {
            return None;
        }
        let sig: String = legs
            .iter()
            .map(|l| format!("{}@{}", l.trip_id, l.dep_min))
            .collect::<Vec<_>>()
            .join("|");
        if non_canceled_sigs.contains(&sig) {
            return None;
        }
        let in_veh_min: i32 = legs.iter().map(|l| (l.arr_min - l.dep_min).max(0)).sum();
        let sched_wait_min = (arr_last - dep0 - in_veh_min).max(0);
        let metrics = McMetrics {
            expected_arr_min: arr_last as f64,
            expected_duration_min: sched_dur as f64,
            p10_duration_min: sched_dur as f64,
            p50_duration_min: sched_dur as f64,
            p80_duration_min: sched_dur as f64,
            p90_duration_min: sched_dur as f64,
            p95_duration_min: sched_dur as f64,
            p90_arr_min: arr_last as f64,
            cvar90_duration_min: sched_dur as f64,
            cvar90_arr_min: arr_last as f64,
            entropic_score_min: sched_dur as f64,
            delta_vs_fastest_min: 0.0,
            prob_within_fastest_20m: 0.0,
            prob_on_time_10m: 0.0,
            prob_on_time_15m: 0.0,
            prob_arrive_by_deadline: params.deadline_min.map(|_| 0.0),
            prob_no_missed_transfer: 0.0,
            prob_zugbindung_lifted_20m: 1.0,
            prob_fahrgastrechte_60m: 0.0,
            is_pareto_optimal: false,
            is_fsd_dominated: false,
            fsd_dominated_by: None,
            arrival_peaks: vec![crate::montecarlo::ArrivalPeak {
                arr_min: arr_last,
                min_arr_min: arr_last,
                max_arr_min: arr_last,
                dur_min: sched_dur,
                prob: 1.0,
                is_plan_a: true,
                is_tail: false,
            }],
            arrival_density: crate::montecarlo::ArrivalDensity {
                start_min: arr_last,
                step_min: 2,
                bins: vec![1000],
                tail_prob: 0.0,
            },
        };
        let itin = ResilientItinerary {
            id: format!("{}@{}", legs[0].trip_id, dep0),
            dep_min: dep0,
            scheduled_arr_min: arr_last,
            scheduled_duration_min: sched_dur,
            scheduled_wait_min: sched_wait_min,
            has_delayed_earlier_catch: false,
            effective_dep_min: dep0,
            effective_arr_min: arr_last,
            effective_duration_min: sched_dur,
            effective_wait_min: sched_wait_min,
            transfers: legs.len() - 1,
            legs,
            transfer_nodes,
            origin_cancel_fallbacks: Vec::new(),
            bottleneck_warnings: Vec::new(),
            is_canceled: true,
            canceled_reason: reason,
            metrics,
            score: 1e12,
            internal_leg_dists: Vec::new(),
            internal_leg_meta: Vec::new(),
            internal_dur_samples: Vec::new(),
        };
        Some((itin, first_can_tid, first_can_dep))
    };

    let mut best_by_key: HashMap<(u32, i32), ResilientItinerary> = HashMap::new();
    let mut record_cand = |segs: Vec<(u32, usize, usize)>| {
        let Some((itin, can_tid, can_dep)) = build_from_segs(&segs) else {
            return;
        };
        let key = (can_tid, can_dep);
        best_by_key
            .entry(key)
            .and_modify(|cur| {
                let better = (itin.scheduled_arr_min, itin.transfers, itin.dep_min, &itin.id)
                    < (cur.scheduled_arr_min, cur.transfers, cur.dep_min, &cur.id);
                if better {
                    *cur = itin.clone();
                }
            })
            .or_insert(itin);
    };

    for &t_idx in &disrupted_trips {
        let trip = &tt.trips[t_idx as usize];
        let n_st = trip.stop_indices.len();
        let trip_can = live.by_trip_idx.get(&t_idx).is_some_and(|l| l.canceled);
        for b in 0..n_st {
            let from_stop = trip.stop_indices[b];
            if !in_corridor.get(from_stop as usize).copied().unwrap_or(false) {
                continue;
            }
            let b_skip = live.is_stop_skipped(tt, t_idx, b);
            let from_hub = tt.stations[from_stop as usize].hub_id;
            let from_is_origin = is_origin.get(from_stop as usize).copied().unwrap_or(false);
            let dep_b = trip.dep_mins[b];

            if from_is_origin && (dep_b < params.min_dep_min || dep_b > params.max_dep_min) {
                continue;
            }

            // Look up optional incoming Leg 0 if boarding at an intermediate hub
            let best_in_leg0 = if !from_is_origin && max_transfers >= 1 {
                prefix_by_hub.get(&from_hub).and_then(|cands| {
                    cands
                        .iter()
                        .filter_map(|&(arr0, dep0, pt_idx, pb, pa)| {
                            if pt_idx == t_idx {
                                return None;
                            }
                            let u_stop = tt.trips[pt_idx as usize].stop_indices[pa];
                            let w = discovery_walk_min(tt, u_stop, from_stop, params);
                            let buf = dep_b - arr0;
                            if buf >= w && buf <= 60 {
                                Some((buf, -dep0, pt_idx, pb, pa))
                            } else {
                                None
                            }
                        })
                        .min_by_key(|x| (x.0, x.1, x.2, x.3, x.4))
                        .map(|(_, _, pt_idx, pb, pa)| (pt_idx, pb, pa))
                })
            } else {
                None
            };

            if !from_is_origin && best_in_leg0.is_none() {
                continue;
            }

            for a in (b + 1)..n_st {
                let to_stop = trip.stop_indices[a];
                if !in_corridor.get(to_stop as usize).copied().unwrap_or(false) {
                    continue;
                }
                let a_skip = live.is_stop_skipped(tt, t_idx, a);
                if !trip_can && !b_skip && !a_skip {
                    continue;
                }
                let to_hub = tt.stations[to_stop as usize].hub_id;
                if to_hub == from_hub {
                    continue;
                }

                let to_is_dest = is_dest.get(to_stop as usize).copied().unwrap_or(false);
                if from_is_origin {
                    let mut seen = HashSet::new();
                    if !leg_hub_check_and_mark(&mut seen, None, trip, b, a) {
                        continue;
                    }
                    if to_is_dest {
                        record_cand(vec![(t_idx, b, a)]);
                    } else if max_transfers >= 1 {
                        if let Some(onward) =
                            trace_onward_sched(to_stop, trip.arr_mins[a], max_transfers - 1, &seen)
                        {
                            let mut segs = Vec::with_capacity(1 + onward.len());
                            segs.push((t_idx, b, a));
                            segs.extend(onward);
                            record_cand(segs);
                        }
                    }
                } else if let Some((pt_idx, pb, pa)) = best_in_leg0 {
                    let pt_trip = &tt.trips[pt_idx as usize];
                    let p_orig_hub = tt.stations[pt_trip.stop_indices[pb] as usize].hub_id;
                    if p_orig_hub == from_hub || p_orig_hub == to_hub {
                        continue;
                    }
                    let mut seen = HashSet::new();
                    if !leg_hub_check_and_mark(&mut seen, None, pt_trip, pb, pa) {
                        continue;
                    }
                    let pt_alight_hub = tt.stations[pt_trip.stop_indices[pa] as usize].hub_id;
                    if !leg_hub_check_and_mark(&mut seen, Some(pt_alight_hub), trip, b, a) {
                        continue;
                    }
                    if to_is_dest {
                        record_cand(vec![(pt_idx, pb, pa), (t_idx, b, a)]);
                    } else if max_transfers >= 2 {
                        if let Some(onward) =
                            trace_onward_sched(to_stop, trip.arr_mins[a], max_transfers - 2, &seen)
                        {
                            let mut segs = Vec::with_capacity(2 + onward.len());
                            segs.push((pt_idx, pb, pa));
                            segs.push((t_idx, b, a));
                            segs.extend(onward);
                            record_cand(segs);
                        }
                    }
                }
            }
        }
    }

    let mut out: Vec<ResilientItinerary> = best_by_key.into_values().collect();
    out.sort_by(|a, b| {
        a.dep_min
            .cmp(&b.dep_min)
            .then_with(|| a.scheduled_arr_min.cmp(&b.scheduled_arr_min))
            .then_with(|| a.transfers.cmp(&b.transfers))
            .then_with(|| a.id.cmp(&b.id))
    });
    out.truncate(12);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delay_model::{norm_station, DelayDist, NUM_BINS};
    use crate::gtfs::{build_day_timetable, Station, StaticFeeds, Trip};
    use crate::montecarlo::enter_rtrp_context;
    use crate::realtime::{SimOverride, TripLiveStatus};
    use crate::rtrp::{
        quantize_loadings_q8, quantize_pmf_q16, RtrpEventRecord, RtrpSnapshot, FLAG_ARRIVAL,
        FLAG_CANCELED, FLAG_DEPARTURE, FLAG_HAS_D_OBS, RTRP_D_OBS_MISSING, RTRP_NUM_BINS,
        RTRP_RANK_R,
    };
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Instant;

    fn build_two_route_fixture() -> (DayTimetable, DelayModel, QueryParams) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model =
            DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        let make_station = |idx: u32, id: &str, name: &str| Station {
            idx,
            gtfs_id: id.to_string(),
            name: name.to_string(),
            raw_name: name.to_string(),
            norm_name: norm_station(name),
            station_key: None,
            hub_id: idx,
            hub_name: name.to_string(),
            zone_label: None,
            lat: 50.0 + (idx as f64) * 0.5,
            lon: 8.0 + (idx as f64) * 0.5,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 2,
            rho: 0.05,
            avg_delay: 0.0,
            avg_added_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };

        let mut pmf_zero_15 = [0.0f32; NUM_BINS];
        pmf_zero_15[0] = 1.0;
        let dist_zero = DelayDist {
            pmf: pmf_zero_15,
            p_cancel: 0.0,
        };

        let mut gtfs_id_to_station = HashMap::new();
        gtfs_id_to_station.insert("A".to_string(), 0);
        gtfs_id_to_station.insert("B".to_string(), 1);

        // fv:FAST: A(480) -> B(540), faster static arrival (540 < 555)
        let t_fast = Trip {
            idx: 0,
            internal_id: "fv:FAST".to_string(),
            raw_trip_id: "FAST".to_string(),
            feed: "fv",
            route_short: "ICE 100".to_string(),
            train_cat: "ICE".to_string(),
            line_clean: "ICE100".to_string(),
            is_long_distance: true,
            service_day_offset: 0,
            stop_indices: vec![0, 1],
            stop_coords: vec![(50.0, 8.0), (50.5, 8.5)],
            stop_child_ids: vec!["A".to_string(), "B".to_string()],
            arr_mins: vec![480, 540],
            dep_mins: vec![480, 540],
            next_corridor_dep_gap_mins: vec![0, 0],
            dists: vec![dist_zero.clone(), dist_zero.clone()],
        };
        // fv:SAFE: A(482) -> B(555), slightly later dep (482 > 480) & slower static arrival (555)
        let t_safe = Trip {
            idx: 1,
            internal_id: "fv:SAFE".to_string(),
            raw_trip_id: "SAFE".to_string(),
            feed: "fv",
            route_short: "ICE 200".to_string(),
            train_cat: "ICE".to_string(),
            line_clean: "ICE200".to_string(),
            is_long_distance: true,
            service_day_offset: 0,
            stop_indices: vec![0, 1],
            stop_coords: vec![(50.0, 8.0), (50.5, 8.5)],
            stop_child_ids: vec!["A".to_string(), "B".to_string()],
            arr_mins: vec![482, 555],
            dep_mins: vec![482, 555],
            next_corridor_dep_gap_mins: vec![0, 0],
            dists: vec![dist_zero.clone(), dist_zero.clone()],
        };

        let mut tt = DayTimetable {
            date_str: "2026-12-14".to_string(),
            is_weekend: false,
            stations: vec![make_station(0, "A", "Stop A"), make_station(1, "B", "Stop B")],
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 2],
            gtfs_id_to_station,
            trips: vec![t_fast, t_safe],
            raw_trip_to_indices: HashMap::new(),
            connections: vec![
                Connection {
                    trip_idx: 0,
                    leg_seq: 0,
                    from_stop: 0,
                    to_stop: 1,
                    dep_min: 480,
                    arr_min: 540,
                    is_long_distance: true,
                },
                Connection {
                    trip_idx: 1,
                    leg_seq: 0,
                    from_stop: 0,
                    to_stop: 1,
                    dep_min: 482,
                    arr_min: 555,
                    is_long_distance: true,
                },
            ],
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };
        tt.build_static_adjacencies();

        let params = QueryParams {
            origin_idx: 0,
            dest_idx: 1,
            origin_nodes: vec![0],
            dest_nodes: vec![1],
            origin_label: None,
            dest_label: None,
            max_transfers: 1,
            mode: TicketMode::Flex,
            deadline_min: None,
            risk_profile: RiskProfile::Balanced,
            theta: 0.025,
            miss_penalty_min: 10.0,
            walk_offset_min: 0,
            walk_pace: WalkPace::Normal,
            hub_walks: HashMap::new(),
            min_dep_min: 0,
            max_dep_min: 1439,
        };
        (tt, model, params)
    }

    fn build_single_event_rtrp(
        trip_id: &str,
        stop_seq: u16,
        flags: u16,
        generated_at_ts: i64,
        bin_idx: usize,
        p_cancel: f32,
        d_obs_min: i16,
    ) -> RtrpSnapshot {
        let mut pmf = [0.0f64; RTRP_NUM_BINS];
        pmf[bin_idx] = 1.0;
        let zeros = [0.0f64; RTRP_RANK_R];
        let ev = RtrpEventRecord {
            stop_seq,
            flags,
            p_cancel,
            pmf_q16: quantize_pmf_q16(&pmf),
            factor_loadings_q8: quantize_loadings_q8(&zeros),
            d_obs_min,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let bytes = RtrpSnapshot::encode(generated_at_ts, generated_at_ts, &[(trip_id, &[ev])])
            .expect("encode rtrp");
        RtrpSnapshot::from_bytes(&bytes).expect("decode rtrp")
    }

    #[test]
    fn test_stage2_dp_rtrp_shifts_route_preference() {
        let (tt, model, params) = build_two_route_fixture();
        let mut live = LiveOverlay::default();
        live.feed_timestamp = Some(10_000);

        // Baseline: static + live delay both 0m -> fv:FAST (arr 540) beats fv:SAFE (arr 555).
        let base_res = query_resilient_routes(&tt, &model, &live, &params);
        assert!(!base_res.itineraries.is_empty());
        assert_eq!(base_res.itineraries[0].legs[0].trip_id, "fv:FAST");

        // (a1) Fresh RTRP predicts severe +40m delay (bin 12 -> [30.5, 45.5], center ~38m) on fv:FAST,
        // while live GTFS-RT still reports nothing (by_trip_idx is empty!).
        // 540 + ~38 = 578 > 555, and fv:SAFE leaves later (482 > 480) -> Stage-2 DP shifts preference to fv:SAFE!
        let snap_delay = build_single_event_rtrp(
            "fv:FAST",
            1,
            FLAG_ARRIVAL,
            10_000,
            12,
            0.0,
            RTRP_D_OBS_MISSING,
        );
        {
            let _g = enter_rtrp_context(Some(Arc::new(Some(snap_delay))), Vec::new());
            let rtrp_res = query_resilient_routes(&tt, &model, &live, &params);
            assert!(!rtrp_res.itineraries.is_empty());
            assert_eq!(
                rtrp_res.itineraries[0].legs[0].trip_id, "fv:SAFE",
                "expected Stage-2 DP to prefer fv:SAFE when RTRP predicts severe delay on fv:FAST"
            );
        }

        // (a2) Fresh RTRP predicts high boarding cancellation (p_cancel = 0.85) at dep stop 0 of fv:FAST.
        let snap_cancel = build_single_event_rtrp(
            "fv:FAST",
            0,
            FLAG_DEPARTURE,
            10_000,
            0,
            0.85,
            RTRP_D_OBS_MISSING,
        );
        {
            let _g = enter_rtrp_context(Some(Arc::new(Some(snap_cancel))), Vec::new());
            let rtrp_can_res = query_resilient_routes(&tt, &model, &live, &params);
            assert!(!rtrp_can_res.itineraries.is_empty());
            assert_eq!(
                rtrp_can_res.itineraries[0].legs[0].trip_id, "fv:SAFE",
                "expected Stage-2 DP to prefer fv:SAFE when RTRP predicts high p_cancel on fv:FAST"
            );
        }

        // (a3) Fresh RTRP marks fv:FAST arrival canceled via FLAG_CANCELED.
        let snap_hard_cancel = build_single_event_rtrp(
            "fv:FAST",
            1,
            FLAG_ARRIVAL | FLAG_CANCELED,
            10_000,
            0,
            1.0,
            RTRP_D_OBS_MISSING,
        );
        {
            let _g = enter_rtrp_context(Some(Arc::new(Some(snap_hard_cancel))), Vec::new());
            let hard_res = query_resilient_routes(&tt, &model, &live, &params);
            assert_eq!(hard_res.itineraries.len(), 1);
            assert_eq!(hard_res.itineraries[0].legs[0].trip_id, "fv:SAFE");
        }

        // (a4) Fresh RTRP marks fv:FAST departure canceled at boarding stop 0 via FLAG_DEPARTURE | FLAG_CANCELED.
        let snap_dep_cancel = build_single_event_rtrp(
            "fv:FAST",
            0,
            FLAG_DEPARTURE | FLAG_CANCELED,
            10_000,
            0,
            1.0,
            RTRP_D_OBS_MISSING,
        );
        {
            let _g = enter_rtrp_context(Some(Arc::new(Some(snap_dep_cancel))), Vec::new());
            let dep_can_res = query_resilient_routes(&tt, &model, &live, &params);
            assert_eq!(dep_can_res.itineraries.len(), 1);
            assert_eq!(dep_can_res.itineraries[0].legs[0].trip_id, "fv:SAFE");
        }
    }

    #[test]
    fn test_stage2_dp_ignores_stale_and_contradicting_rtrp() {
        let (tt, model, params) = build_two_route_fixture();

        // (b1) Stale RTRP (> 900s older than feed_timestamp): severe delay on fv:FAST must be ignored.
        let mut live_stale = LiveOverlay::default();
        live_stale.feed_timestamp = Some(10_000);
        let stale_snap = build_single_event_rtrp(
            "fv:FAST",
            1,
            FLAG_ARRIVAL | FLAG_CANCELED,
            9_000, // age = 1000s > RTRP_MAX_AGE_SECS (900s)
            12,
            1.0,
            RTRP_D_OBS_MISSING,
        );
        live_stale.rtrp = Some(Arc::new(Some(stale_snap.clone())));
        {
            let _g = enter_rtrp_context(Some(Arc::new(Some(stale_snap))), Vec::new());
            let res = query_resilient_routes(&tt, &model, &live_stale, &params);
            assert!(!res.itineraries.is_empty());
            assert_eq!(
                res.itineraries[0].legs[0].trip_id, "fv:FAST",
                "stale RTRP snapshot (>900s) must be ignored in Stage-2 DP"
            );
        }

        // (b2) Contradicting RTRP: live GTFS-RT says fv:FAST has 0m delay, while fresh RTRP carries
        // stale observation d_obs_min = 6 (>= 4m diff) and severe delay/cancel -> must be ignored!
        let mut live_contra = LiveOverlay::default();
        live_contra.feed_timestamp = Some(10_000);
        live_contra.by_trip_idx.insert(
            0,
            TripLiveStatus {
                delay_min: Some(0),
                canceled: false,
                is_simulated: false,
                source: "test".to_string(),
                stop_arr_delays: HashMap::new(),
                stop_dep_delays: HashMap::new(),
                skipped_stops: HashSet::new(),
            },
        );
        let contra_snap = build_single_event_rtrp(
            "fv:FAST",
            1,
            FLAG_ARRIVAL | FLAG_HAS_D_OBS,
            10_000,
            12, // +38m predicted
            0.0,
            6, // d_obs=6m contradicts live 0m (diff >= 4m)
        );
        {
            let _g = enter_rtrp_context(Some(Arc::new(Some(contra_snap))), Vec::new());
            let res = query_resilient_routes(&tt, &model, &live_contra, &params);
            assert!(!res.itineraries.is_empty());
            assert_eq!(
                res.itineraries[0].legs[0].trip_id, "fv:FAST",
                "live-contradicting RTRP event (>=4m diff) must be ignored in Stage-2 DP"
            );
        }
    }

    #[test]
    fn test_stage2_dp_sim_override_precedence_over_rtrp() {
        let (tt, model, params) = build_two_route_fixture();
        let mut live = LiveOverlay::default();
        live.feed_timestamp = Some(10_000);

        // (c1) Fresh RTRP cancels fv:FAST, so without ?sim= Stage-2 DP picks fv:SAFE.
        // With stateless ?sim=fv:FAST:0 in SimOverride, ?sim= must win and restore fv:FAST as #1!
        let snap_cancel = build_single_event_rtrp(
            "fv:FAST",
            1,
            FLAG_ARRIVAL | FLAG_CANCELED,
            10_000,
            12,
            1.0,
            RTRP_D_OBS_MISSING,
        );
        {
            let _g = enter_rtrp_context(
                Some(Arc::new(Some(snap_cancel.clone()))),
                vec![SimOverride {
                    trip_id: "fv:FAST".to_string(),
                    delay_min: 0,
                    canceled: false,
                }],
            );
            let res = query_resilient_routes(&tt, &model, &live, &params);
            assert!(!res.itineraries.is_empty());
            assert_eq!(
                res.itineraries[0].legs[0].trip_id, "fv:FAST",
                "?sim=fv:FAST:0 must override canceling RTRP in Stage-2 DP"
            );
        }

        // Also verify when apply_sim_overrides was applied to LiveOverlay directly (HTTP handler path)
        let mut live_with_sim = live.clone();
        live_with_sim.apply_sim_overrides(
            &tt,
            &[SimOverride {
                trip_id: "fv:FAST".to_string(),
                delay_min: 0,
                canceled: false,
            }],
        );
        {
            let _g = enter_rtrp_context(
                Some(Arc::new(Some(snap_cancel))),
                vec![SimOverride {
                    trip_id: "fv:FAST".to_string(),
                    delay_min: 0,
                    canceled: false,
                }],
            );
            let res = query_resilient_routes(&tt, &model, &live_with_sim, &params);
            assert!(!res.itineraries.is_empty());
            assert_eq!(res.itineraries[0].legs[0].trip_id, "fv:FAST");
        }

        // (c2) Conversely, fresh RTRP says fv:FAST is 0m on-time, while ?sim=fv:FAST:45
        // forces +45m delay on fv:FAST -> Stage-2 DP must shift to fv:SAFE!
        let snap_ontime = build_single_event_rtrp(
            "fv:FAST",
            1,
            FLAG_ARRIVAL,
            10_000,
            0,
            0.0,
            RTRP_D_OBS_MISSING,
        );
        {
            let _g = enter_rtrp_context(
                Some(Arc::new(Some(snap_ontime))),
                vec![SimOverride {
                    trip_id: "fv:FAST".to_string(),
                    delay_min: 45,
                    canceled: false,
                }],
            );
            let res = query_resilient_routes(&tt, &model, &live, &params);
            assert!(!res.itineraries.is_empty());
            assert_eq!(
                res.itineraries[0].legs[0].trip_id, "fv:SAFE",
                "?sim=fv:FAST:45 must override on-time RTRP in Stage-2 DP"
            );
        }
    }

    #[test]
    fn test_stage2_dp_rtrp_latency_under_200ms() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let raw_dir = root.join("data/raw");
        if !raw_dir.join("fv_free.zip").exists() || !raw_dir.join("rv_free.zip").exists() {
            return;
        }
        let model =
            DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");
        let feeds = StaticFeeds::load_from_dir(&raw_dir).expect("load static feeds");
        let date = chrono::NaiveDate::from_ymd_opt(2026, 12, 16).unwrap();
        let tt = build_day_timetable(&feeds, &model, date).expect("build day timetable");

        let find_nodes = |needle: &str| -> Vec<u32> {
            let norm = norm_station(needle);
            tt.stations
                .iter()
                .filter(|s| s.norm_name.contains(&norm))
                .map(|s| s.idx)
                .collect()
        };
        let orig = find_nodes("Berlin Hbf");
        let dest = find_nodes("München Hbf");
        if orig.is_empty() || dest.is_empty() {
            return;
        }

        // Build a synthetic fresh RTRP snapshot covering ~1500 active FV/RV trips in the morning window
        let mut pmf = [0.0f64; RTRP_NUM_BINS];
        pmf[0] = 0.70;
        pmf[4] = 0.20;
        pmf[8] = 0.10;
        let pmf_q16 = quantize_pmf_q16(&pmf);
        let zeros = [0.0f64; RTRP_RANK_R];
        let l_q8 = quantize_loadings_q8(&zeros);
        let mut trip_events: Vec<(&str, Vec<RtrpEventRecord>)> = Vec::new();
        for t in tt.trips.iter().take(1500) {
            let mut evs = Vec::with_capacity(t.stop_indices.len());
            for pos in 0..t.stop_indices.len() {
                evs.push(RtrpEventRecord {
                    stop_seq: pos as u16,
                    flags: FLAG_ARRIVAL,
                    p_cancel: 0.02,
                    pmf_q16,
                    factor_loadings_q8: l_q8,
                    d_obs_min: RTRP_D_OBS_MISSING,
                    overtake_wait_lb_min: 0,
                    umlauf_wait_lb_min: 0,
                });
            }
            trip_events.push((t.internal_id.as_str(), evs));
        }
        let borrowed: Vec<(&str, &[RtrpEventRecord])> =
            trip_events.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let bytes = RtrpSnapshot::encode(10_000, 10_000, &borrowed).expect("encode bench rtrp");
        let snap = RtrpSnapshot::from_bytes(&bytes).expect("decode bench rtrp");

        let mut live = LiveOverlay::default();
        live.feed_timestamp = Some(10_000);
        let params = QueryParams {
            origin_idx: orig[0],
            dest_idx: dest[0],
            origin_nodes: orig,
            dest_nodes: dest,
            origin_label: Some("Berlin Hbf".to_string()),
            dest_label: Some("München Hbf".to_string()),
            max_transfers: 2,
            mode: TicketMode::Flex,
            deadline_min: None,
            risk_profile: RiskProfile::Balanced,
            theta: 0.025,
            miss_penalty_min: 10.0,
            walk_offset_min: 0,
            walk_pace: WalkPace::Normal,
            hub_walks: HashMap::new(),
            min_dep_min: 480,
            max_dep_min: 660,
        };

        let _g = enter_rtrp_context(Some(Arc::new(Some(snap))), Vec::new());
        // Warmup query
        let warm = query_resilient_routes(&tt, &model, &live, &params);
        assert!(!warm.itineraries.is_empty());

        let mut times_ms = Vec::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            let res = query_resilient_routes(&tt, &model, &live, &params);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(!res.itineraries.is_empty());
            times_ms.push(ms);
        }
        times_ms.sort_by(|a, b| a.total_cmp(b));
        let median_ms = times_ms[1];
        eprintln!(
            "[bench] Stage-2+3 RTRP routing Berlin Hbf -> München Hbf times_ms={:?}, median={:.2}ms",
            times_ms, median_ms
        );
        assert!(
            median_ms < 200.0,
            "Stage-2+3 RTRP routing median {:.2}ms exceeded 200ms budget",
            median_ms
        );
    }

    #[test]
    fn test_canceled_and_partial_skipped_rows_and_bypass_routing() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");
        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let dz = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };

        let mk_st = |idx: u32, id: &str| Station {
            idx,
            gtfs_id: id.into(),
            name: id.into(),
            raw_name: id.into(),
            norm_name: norm_station(id),
            station_key: None,
            hub_id: idx,
            hub_name: id.into(),
            zone_label: None,
            lat: 50.0,
            lon: 8.0,
            daily_departures: 100,
            min_transfer_min: 4,
            floor_transfer_min: 2,
            rho: 0.1,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let mut gmap = HashMap::new();
        gmap.insert("A".into(), 0);
        gmap.insert("B".into(), 1);
        gmap.insert("C".into(), 2);

        // T_CANCEL: A -> C (canceled at trip level)
        // T_SKIP_DEST: A -> C (stop C skipped - Teilausfall)
        // T_BYPASS: A -> B (skipped) -> C (active bypass!)
        // T_OK: A -> C (runs normally, slightly slower)
        let trips = vec![
            Trip {
                idx: 0, internal_id: "fv:T_CANCEL".into(), raw_trip_id: "T_CANCEL".into(), feed: "fv".into(),
                route_short: "ICE 10".into(), train_cat: "ICE".into(), line_clean: "ICE10".into(),
                is_long_distance: true, service_day_offset: 0,
                stop_indices: vec![0, 2], stop_coords: vec![(50.0, 8.0); 2],
                stop_child_ids: vec!["A".into(), "C".into()],
                arr_mins: vec![500, 540], dep_mins: vec![500, 540],
                next_corridor_dep_gap_mins: vec![0, 0], dists: vec![dz.clone(); 2],
            },
            Trip {
                idx: 1, internal_id: "fv:T_SKIP_DEST".into(), raw_trip_id: "T_SKIP_DEST".into(), feed: "fv".into(),
                route_short: "ICE 20".into(), train_cat: "ICE".into(), line_clean: "ICE20".into(),
                is_long_distance: true, service_day_offset: 0,
                stop_indices: vec![0, 1, 2], stop_coords: vec![(50.0, 8.0); 3],
                stop_child_ids: vec!["A".into(), "B".into(), "C".into()],
                arr_mins: vec![510, 530, 550], dep_mins: vec![510, 532, 550],
                next_corridor_dep_gap_mins: vec![0; 3], dists: vec![dz.clone(); 3],
            },
            Trip {
                idx: 2, internal_id: "fv:T_BYPASS".into(), raw_trip_id: "T_BYPASS".into(), feed: "fv".into(),
                route_short: "ICE 42".into(), train_cat: "ICE".into(), line_clean: "ICE42".into(),
                is_long_distance: true, service_day_offset: 0,
                stop_indices: vec![0, 1, 2], stop_coords: vec![(50.0, 8.0); 3],
                stop_child_ids: vec!["A".into(), "B".into(), "C".into()],
                arr_mins: vec![520, 540, 565], dep_mins: vec![520, 542, 565],
                next_corridor_dep_gap_mins: vec![0; 3], dists: vec![dz.clone(); 3],
            },
            Trip {
                idx: 3, internal_id: "fv:T_OK".into(), raw_trip_id: "T_OK".into(), feed: "fv".into(),
                route_short: "ICE 30".into(), train_cat: "ICE".into(), line_clean: "ICE30".into(),
                is_long_distance: true, service_day_offset: 0,
                stop_indices: vec![0, 2], stop_coords: vec![(50.0, 8.0); 2],
                stop_child_ids: vec!["A".into(), "C".into()],
                arr_mins: vec![530, 590], dep_mins: vec![530, 590],
                next_corridor_dep_gap_mins: vec![0, 0], dists: vec![dz.clone(); 2],
            },
        ];
        let mut raw_map = HashMap::new();
        raw_map.insert("T_CANCEL".into(), vec![0]);
        raw_map.insert("T_SKIP_DEST".into(), vec![1]);
        raw_map.insert("T_BYPASS".into(), vec![2]);
        raw_map.insert("T_OK".into(), vec![3]);
        let connections = vec![
            Connection { trip_idx: 0, leg_seq: 0, from_stop: 0, to_stop: 2, dep_min: 500, arr_min: 540, is_long_distance: true },
            Connection { trip_idx: 1, leg_seq: 0, from_stop: 0, to_stop: 1, dep_min: 510, arr_min: 530, is_long_distance: true },
            Connection { trip_idx: 1, leg_seq: 1, from_stop: 1, to_stop: 2, dep_min: 532, arr_min: 550, is_long_distance: true },
            Connection { trip_idx: 2, leg_seq: 0, from_stop: 0, to_stop: 1, dep_min: 520, arr_min: 540, is_long_distance: true },
            Connection { trip_idx: 2, leg_seq: 1, from_stop: 1, to_stop: 2, dep_min: 542, arr_min: 565, is_long_distance: true },
            Connection { trip_idx: 3, leg_seq: 0, from_stop: 0, to_stop: 2, dep_min: 530, arr_min: 590, is_long_distance: true },
        ];
        let mut tt = DayTimetable {
            date_str: "2026-12-16".into(), is_weekend: false,
            stations: vec![mk_st(0, "A"), mk_st(1, "B"), mk_st(2, "C")],
            hubs: vec![], footpaths: vec![vec![]; 3], gtfs_id_to_station: gmap,
            trips, raw_trip_to_indices: raw_map, connections,
            static_fwd_all: vec![], static_bwd_all: vec![], static_fwd_reg: vec![], static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(), hub_platforms_cfg: Default::default(), kopfbahnhof_keys: Default::default(),
        };
        tt.build_static_adjacencies();

        let mut live = LiveOverlay { date_str: "2026-12-16".into(), ..Default::default() };
        live.by_trip_idx.insert(0, TripLiveStatus {
            delay_min: None, canceled: true, is_simulated: false, source: "test".into(),
            stop_arr_delays: HashMap::new(), stop_dep_delays: HashMap::new(), skipped_stops: HashSet::new(),
        });
        let mut skip_c = HashSet::new();
        skip_c.insert(2u32);
        live.by_trip_idx.insert(1, TripLiveStatus {
            delay_min: None, canceled: false, is_simulated: false, source: "test".into(),
            stop_arr_delays: HashMap::new(), stop_dep_delays: HashMap::new(), skipped_stops: skip_c,
        });
        let mut skip_b = HashSet::new();
        skip_b.insert(1u32);
        live.by_trip_idx.insert(2, TripLiveStatus {
            delay_min: None, canceled: false, is_simulated: false, source: "test".into(),
            stop_arr_delays: HashMap::new(), stop_dep_delays: HashMap::new(), skipped_stops: skip_b,
        });

        let params = QueryParams {
            origin_idx: 0, dest_idx: 2, origin_nodes: vec![0], dest_nodes: vec![2],
            origin_label: None, dest_label: None, max_transfers: 2, mode: TicketMode::Flex,
            deadline_min: None, risk_profile: RiskProfile::Balanced, theta: 0.025,
            miss_penalty_min: 10.0, walk_offset_min: 0, walk_pace: WalkPace::Normal,
            hub_walks: HashMap::new(), min_dep_min: 480, max_dep_min: 600,
        };
        let res = query_resilient_routes(&tt, &model, &live, &params);

        let can0 = res.itineraries.iter().find(|it| it.legs[0].trip_id == "fv:T_CANCEL").expect("T_CANCEL visible");
        assert!(can0.is_canceled);
        assert!(can0.canceled_reason.as_deref().unwrap().contains("canceled"));

        let can1 = res.itineraries.iter().find(|it| it.legs[0].trip_id == "fv:T_SKIP_DEST").expect("T_SKIP_DEST visible");
        assert!(can1.is_canceled);
        assert!(can1.canceled_reason.as_deref().unwrap().contains("skips C"));

        // T_BYPASS skips intermediate stop B, so A -> C stays active and must NOT also emit a fake canceled row!
        let bypass = res.itineraries.iter().find(|it| it.legs[0].trip_id == "fv:T_BYPASS").expect("T_BYPASS A->C active");
        assert!(!bypass.is_canceled);
        assert!(
            !res.itineraries.iter().any(|it| it.is_canceled && it.legs[0].trip_id == "fv:T_BYPASS"),
            "T_BYPASS must not appear as a spurious canceled row"
        );

        let ok = res.itineraries.iter().find(|it| it.legs[0].trip_id == "fv:T_OK").expect("T_OK active");
        assert!(!ok.is_canceled);

        assert_ne!(res.best_tradeoff_id.as_deref(), Some(can0.id.as_str()));
        assert_ne!(res.best_tradeoff_id.as_deref(), Some(can1.id.as_str()));
        assert_ne!(res.best_mean_id.as_deref(), Some(can0.id.as_str()));
        assert_ne!(res.best_reliable_id.as_deref(), Some(can1.id.as_str()));
    }

    #[test]
    fn test_stage2_dp_systemanschluss_hold_and_platform_swap_alignment() {
        use crate::gtfs::{HoldPolicyEntry, Station, SystemanschlussHoldsConfig, Trip};

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");
        let mk_st = |idx: u32, name: &str| Station {
            idx,
            gtfs_id: format!("S{idx}"),
            name: name.into(),
            raw_name: name.into(),
            norm_name: name.to_lowercase(),
            station_key: Some(name.to_lowercase()),
            hub_id: idx,
            hub_name: name.into(),
            zone_label: None,
            lat: 51.0,
            lon: 9.0,
            daily_departures: 100,
            min_transfer_min: 4,
            floor_transfer_min: 2,
            rho: 0.1,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let mut gmap = HashMap::new();
        gmap.insert("S0".into(), 0u32);
        gmap.insert("S1".into(), 1u32);
        gmap.insert("S2".into(), 2u32);

        let mut d_pmf_plus2 = [0.0f32; NUM_BINS];
        d_pmf_plus2[2] = 1.0; // bin 2 => +2m delay
        let dist_plus2 = DelayDist { pmf: d_pmf_plus2, p_cancel: 0.0 };
        let mut d_pmf_zero = [0.0f32; NUM_BINS];
        d_pmf_zero[0] = 1.0;
        let dist_zero = DelayDist { pmf: d_pmf_zero, p_cancel: 0.0 };

        // Leg 1 arrives at S1 (hannover hbf) at 600 (+2m -> 602, ready=602+4=606).
        // Systemanschluss ICE departs S1 at 604 (2m deficit!) with corridor gap 120m (so next is 724).
        let trips = vec![
            Trip {
                idx: 0, internal_id: "rv:F1".into(), raw_trip_id: "F1".into(), feed: "rv".into(),
                route_short: "RE1".into(), train_cat: "RE".into(), line_clean: "RE1".into(),
                is_long_distance: false, service_day_offset: 0,
                stop_indices: vec![0, 1], stop_coords: vec![(51.0, 9.0); 2],
                stop_child_ids: vec!["S0".into(), "S1_track1".into()],
                arr_mins: vec![560, 600], dep_mins: vec![560, 600],
                next_corridor_dep_gap_mins: vec![60, 60],
                dists: vec![dist_zero.clone(), dist_plus2.clone()],
            },
            Trip {
                idx: 1, internal_id: "fv:SYS".into(), raw_trip_id: "SYS".into(), feed: "fv".into(),
                route_short: "ICE20".into(), train_cat: "ICE".into(), line_clean: "ICE20".into(),
                is_long_distance: true, service_day_offset: 0,
                stop_indices: vec![1, 2], stop_coords: vec![(51.0, 9.0); 2],
                stop_child_ids: vec!["S1_track1".into(), "S2".into()],
                arr_mins: vec![604, 650], dep_mins: vec![604, 650],
                next_corridor_dep_gap_mins: vec![120, 0],
                dists: vec![dist_zero.clone(), dist_zero.clone()],
            },
            Trip {
                idx: 2, internal_id: "fv:NEXT".into(), raw_trip_id: "NEXT".into(), feed: "fv".into(),
                route_short: "ICE22".into(), train_cat: "ICE".into(), line_clean: "ICE22".into(),
                is_long_distance: true, service_day_offset: 0,
                stop_indices: vec![1, 2], stop_coords: vec![(51.0, 9.0); 2],
                stop_child_ids: vec!["S1_track1".into(), "S2".into()],
                arr_mins: vec![724, 770], dep_mins: vec![724, 770],
                next_corridor_dep_gap_mins: vec![120, 0],
                dists: vec![dist_zero.clone(), dist_zero.clone()],
            },
        ];
        let mut raw_map = HashMap::new();
        raw_map.insert("F1".into(), vec![0]);
        raw_map.insert("SYS".into(), vec![1]);
        raw_map.insert("NEXT".into(), vec![2]);
        let connections = vec![
            Connection { trip_idx: 0, leg_seq: 0, from_stop: 0, to_stop: 1, dep_min: 560, arr_min: 600, is_long_distance: false },
            Connection { trip_idx: 1, leg_seq: 0, from_stop: 1, to_stop: 2, dep_min: 604, arr_min: 650, is_long_distance: true },
            Connection { trip_idx: 2, leg_seq: 0, from_stop: 1, to_stop: 2, dep_min: 724, arr_min: 770, is_long_distance: true },
        ];

        let mut policies = HashMap::new();
        policies.insert(
            "FV|tier1|90_179m".into(),
            HoldPolicyEntry { label: Some("FV|tier1|90_179m".into()), max_hold_min: 8.0, p_le2: 0.90, p_2_5: 0.50, p_5_8: 0.20, p_8_10: 0.0 },
        );
        let mut tier1_keys = HashSet::new();
        tier1_keys.insert("hannover hbf".into());
        let sys_cfg = SystemanschlussHoldsConfig {
            late_night_start_min: 1320,
            late_night_end_min: 360,
            non_system_max_gap_min: 45,
            tier1_station_keys: tier1_keys,
            policies,
        };

        let mut tt_no_hold = DayTimetable {
            date_str: "2026-12-16".into(), is_weekend: false,
            stations: vec![mk_st(0, "Origin"), mk_st(1, "Hannover Hbf"), mk_st(2, "Dest")],
            hubs: vec![], footpaths: vec![vec![]; 3], gtfs_id_to_station: gmap.clone(),
            trips: trips.clone(), raw_trip_to_indices: raw_map.clone(), connections: connections.clone(),
            static_fwd_all: vec![], static_bwd_all: vec![], static_fwd_reg: vec![], static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(), hub_platforms_cfg: Default::default(), kopfbahnhof_keys: Default::default(),
        };
        tt_no_hold.build_static_adjacencies();
        let mut tt_hold = DayTimetable {
            date_str: "2026-12-16".into(), is_weekend: false,
            stations: vec![mk_st(0, "Origin"), mk_st(1, "Hannover Hbf"), mk_st(2, "Dest")],
            hubs: vec![], footpaths: vec![vec![]; 3], gtfs_id_to_station: gmap,
            trips, raw_trip_to_indices: raw_map, connections,
            static_fwd_all: vec![], static_bwd_all: vec![], static_fwd_reg: vec![], static_bwd_reg: vec![],
            systemanschluss_cfg: sys_cfg, hub_platforms_cfg: Default::default(), kopfbahnhof_keys: Default::default(),
        };
        tt_hold.build_static_adjacencies();

        // Test hold probability helper: without policy deficit=2 => FV default 0.12; with tier1 policy => 0.90
        let pe_sys = ProfileEntry {
            trip_idx: 1, board_leg: 0, alight_leg: 1, rem_rounds: 0, dep_min: 604, sched_arr: 650,
            expected_arr: 650.0, entropic_arr: 650.0, sota_prob: 1.0,
        };
        let p_def = stage2_eval_hold_prob(&tt_no_hold, 1, &pe_sys, 2.0);
        let p_pol = stage2_eval_hold_prob(&tt_hold, 1, &pe_sys, 2.0);
        assert!((p_def - 0.12).abs() < 1e-6);
        assert!((p_pol - 0.90).abs() < 1e-6);

        // Test platform swap penalty reduces effective catch on tight same-platform transfer
        let mut cats_sw = HashMap::new();
        cats_sw.insert("RE".into(), 0.25);
        cats_sw.insert("ICE".into(), 0.25);
        tt_hold.hub_platforms_cfg.p_swap_by_hub_cat.insert("hannover hbf".into(), cats_sw);
        tt_hold.hub_platforms_cfg.platform_swap_penalty_min = 3.0;

        let params = QueryParams {
            origin_idx: 0, dest_idx: 2, origin_nodes: vec![0], dest_nodes: vec![2],
            origin_label: None, dest_label: None, max_transfers: 2, mode: TicketMode::Flex,
            deadline_min: None, risk_profile: RiskProfile::Balanced, theta: 0.025,
            miss_penalty_min: 10.0, walk_offset_min: 0, walk_pace: WalkPace::Normal,
            hub_walks: HashMap::new(), min_dep_min: 540, max_dep_min: 600,
        };
        let live = LiveOverlay { date_str: "2026-12-16".into(), ..Default::default() };
        let res_hold = query_resilient_routes(&tt_hold, &model, &live, &params);
        assert!(!res_hold.itineraries.is_empty(), "Stage 2 + 3 hold itinerary must not be pruned");
        assert!(res_hold.query_ms < 25.0, "Stage 2 hold/swap alignment latency regression: {}", res_hold.query_ms);

        // Also test stage2_eval_swap_prob returns > 0 for same exact child track with hub swap rates
        let ctx_sw = Stage2EvalCtx {
            tt: &tt_hold, model: &model, params: &params, r: 1,
            theta: 0.025, dp_theta: 0.025, miss_pen: 10.0,
            deadline_mode: false, prev_round_has_live: false,
            is_dest: &[false, false, true], can_alight: &[true, true, true],
            same_node_walks: &[4, 4, 4], live_dist_slot: &[u32::MAX; 3],
            live_dist_vec: &[], live_board_can: &[],
            stop_profiles: &[], alight_profiles: &[],
            live_dep_entries: &[], alight_live_entries: &[],
            live_dep_max_lead: &[], live_dep_bucket_mask: &[],
            alight_live_max_lead: &[], alight_live_bucket_mask: &[],
        };
        let p_sw = stage2_eval_swap_prob(&ctx_sw, 1, 1, &tt_hold.trips[0], 1, &pe_sys);
        assert!(p_sw > 0.40, "Expected non-zero platform swap prob on same child track: {p_sw}");
        // Cross-zone footpath (board_stop != hub_v) must match Stage 3 platform_transfer_info (0.0)
        let p_sw_cross = stage2_eval_swap_prob(&ctx_sw, 1, 2, &tt_hold.trips[0], 1, &pe_sys);
        assert_eq!(p_sw_cross, 0.0, "Cross-zone footpath transfer must have 0.0 platform swap prob");
    }

    #[test]
    fn test_recover_canceled_rejects_passthrough_backtracking_and_dominated_routes() {
        use crate::gtfs::{Station, Trip};

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");
        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let dz = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };

        // 0: Schifferstadt (origin), 1: Mannheim Hbf, 2: Mannheim ARENA, 3: Dest (dest)
        let mk_st = |idx: u32, id: &str| Station {
            idx,
            gtfs_id: id.into(),
            name: id.into(),
            raw_name: id.into(),
            norm_name: id.to_lowercase(),
            station_key: Some(id.to_lowercase()),
            hub_id: idx,
            hub_name: id.into(),
            zone_label: None,
            lat: 49.45 + 0.01 * (idx as f64),
            lon: 8.45,
            daily_departures: 100,
            min_transfer_min: 4,
            floor_transfer_min: 2,
            rho: 0.1,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let mut gmap = HashMap::new();
        gmap.insert("SCH".into(), 0u32);
        gmap.insert("MA".into(), 1u32);
        gmap.insert("ARENA".into(), 2u32);
        gmap.insert("DST".into(), 3u32);

        // Build scenario:
        // Trip 0 (S2): SCH(720) -> MA(730) -> ARENA(736) [non-canceled prefix passing through MA!]
        // Trip 1 (S5 canceled): ARENA(742) -> MA(748) [loops BACK to MA!]
        // Trip 2 (ICE 11): MA(755) -> DST(820) [onward to Dest]
        // Trip 3 (RE_FAST canceled): SCH(731, 12:11) -> DST(850, 14:10) [genuinely earlier/faster canceled direct]
        // Trip 4 (RE_LATER active): SCH(739, 12:19) -> DST(880, 14:40) [slower active route]
        // Trip 5 (RE_DOM_CAN canceled): SCH(735, 12:15) -> DST(890, 14:50) [dominated by Trip 4: dep 739>=735, arr 880<=890, transfers 0<=0]
        let trips = vec![
            Trip {
                idx: 0, internal_id: "rv:S2".into(), raw_trip_id: "S2".into(), feed: "rv".into(),
                route_short: "S2".into(), train_cat: "S".into(), line_clean: "S2".into(),
                is_long_distance: false, service_day_offset: 0,
                stop_indices: vec![0, 1, 2], stop_coords: vec![(49.45, 8.45); 3],
                stop_child_ids: vec!["SCH".into(), "MA".into(), "ARENA".into()],
                arr_mins: vec![720, 730, 736], dep_mins: vec![720, 731, 736],
                next_corridor_dep_gap_mins: vec![30; 3], dists: vec![dz.clone(); 3],
            },
            Trip {
                idx: 1, internal_id: "rv:S5_CAN".into(), raw_trip_id: "S5_CAN".into(), feed: "rv".into(),
                route_short: "S5".into(), train_cat: "S".into(), line_clean: "S5".into(),
                is_long_distance: false, service_day_offset: 0,
                stop_indices: vec![2, 1], stop_coords: vec![(49.45, 8.45); 2],
                stop_child_ids: vec!["ARENA".into(), "MA".into()],
                arr_mins: vec![742, 748], dep_mins: vec![742, 748],
                next_corridor_dep_gap_mins: vec![30; 2], dists: vec![dz.clone(); 2],
            },
            Trip {
                idx: 2, internal_id: "fv:ICE11".into(), raw_trip_id: "ICE11".into(), feed: "fv".into(),
                route_short: "ICE 11".into(), train_cat: "ICE".into(), line_clean: "ICE11".into(),
                is_long_distance: true, service_day_offset: 0,
                stop_indices: vec![1, 3], stop_coords: vec![(49.45, 8.45); 2],
                stop_child_ids: vec!["MA".into(), "DST".into()],
                arr_mins: vec![755, 820], dep_mins: vec![755, 820],
                next_corridor_dep_gap_mins: vec![60; 2], dists: vec![dz.clone(); 2],
            },
            Trip {
                idx: 3, internal_id: "rv:FAST_CAN".into(), raw_trip_id: "FAST_CAN".into(), feed: "rv".into(),
                route_short: "RE1".into(), train_cat: "RE".into(), line_clean: "RE1".into(),
                is_long_distance: false, service_day_offset: 0,
                stop_indices: vec![0, 3], stop_coords: vec![(49.45, 8.45); 2],
                stop_child_ids: vec!["SCH".into(), "DST".into()],
                arr_mins: vec![731, 850], dep_mins: vec![731, 850],
                next_corridor_dep_gap_mins: vec![60; 2], dists: vec![dz.clone(); 2],
            },
            Trip {
                idx: 4, internal_id: "rv:ACT_OK".into(), raw_trip_id: "ACT_OK".into(), feed: "rv".into(),
                route_short: "RE2".into(), train_cat: "RE".into(), line_clean: "RE2".into(),
                is_long_distance: false, service_day_offset: 0,
                stop_indices: vec![0, 3], stop_coords: vec![(49.45, 8.45); 2],
                stop_child_ids: vec!["SCH".into(), "DST".into()],
                arr_mins: vec![739, 880], dep_mins: vec![739, 880],
                next_corridor_dep_gap_mins: vec![60; 2], dists: vec![dz.clone(); 2],
            },
            Trip {
                idx: 5, internal_id: "rv:DOM_CAN".into(), raw_trip_id: "DOM_CAN".into(), feed: "rv".into(),
                route_short: "RE3".into(), train_cat: "RE".into(), line_clean: "RE3".into(),
                is_long_distance: false, service_day_offset: 0,
                stop_indices: vec![0, 3], stop_coords: vec![(49.45, 8.45); 2],
                stop_child_ids: vec!["SCH".into(), "DST".into()],
                arr_mins: vec![735, 890], dep_mins: vec![735, 890],
                next_corridor_dep_gap_mins: vec![60; 2], dists: vec![dz.clone(); 2],
            },
        ];
        let mut raw_map = HashMap::new();
        raw_map.insert("S2".into(), vec![0]);
        raw_map.insert("S5_CAN".into(), vec![1]);
        raw_map.insert("ICE11".into(), vec![2]);
        raw_map.insert("FAST_CAN".into(), vec![3]);
        raw_map.insert("ACT_OK".into(), vec![4]);
        raw_map.insert("DOM_CAN".into(), vec![5]);
        let connections = vec![
            Connection { trip_idx: 0, leg_seq: 0, from_stop: 0, to_stop: 1, dep_min: 720, arr_min: 730, is_long_distance: false },
            Connection { trip_idx: 0, leg_seq: 1, from_stop: 1, to_stop: 2, dep_min: 731, arr_min: 736, is_long_distance: false },
            Connection { trip_idx: 1, leg_seq: 0, from_stop: 2, to_stop: 1, dep_min: 742, arr_min: 748, is_long_distance: false },
            Connection { trip_idx: 2, leg_seq: 0, from_stop: 1, to_stop: 3, dep_min: 755, arr_min: 820, is_long_distance: true },
            Connection { trip_idx: 3, leg_seq: 0, from_stop: 0, to_stop: 3, dep_min: 731, arr_min: 850, is_long_distance: false },
            Connection { trip_idx: 4, leg_seq: 0, from_stop: 0, to_stop: 3, dep_min: 739, arr_min: 880, is_long_distance: false },
            Connection { trip_idx: 5, leg_seq: 0, from_stop: 0, to_stop: 3, dep_min: 735, arr_min: 890, is_long_distance: false },
        ];

        let mut tt = DayTimetable {
            date_str: "2026-12-16".into(), is_weekend: false,
            stations: vec![mk_st(0, "Schifferstadt"), mk_st(1, "Mannheim Hbf"), mk_st(2, "Mannheim ARENA"), mk_st(3, "Dest")],
            hubs: vec![], footpaths: vec![vec![]; 4], gtfs_id_to_station: gmap,
            trips, raw_trip_to_indices: raw_map, connections,
            static_fwd_all: vec![], static_bwd_all: vec![], static_fwd_reg: vec![], static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(), hub_platforms_cfg: Default::default(), kopfbahnhof_keys: Default::default(),
        };
        tt.build_static_adjacencies();

        let mut live = LiveOverlay { date_str: "2026-12-16".into(), ..Default::default() };
        for tid in [1u32, 3u32, 5u32] {
            live.by_trip_idx.insert(tid, TripLiveStatus {
                delay_min: None, canceled: true, is_simulated: false, source: "test".into(),
                stop_arr_delays: HashMap::new(), stop_dep_delays: HashMap::new(), skipped_stops: HashSet::new(),
            });
        }
        let params = QueryParams {
            origin_idx: 0, dest_idx: 3, origin_nodes: vec![0], dest_nodes: vec![3],
            origin_label: None, dest_label: None, max_transfers: 2, mode: TicketMode::Flex,
            deadline_min: None, risk_profile: RiskProfile::Balanced, theta: 0.025,
            miss_penalty_min: 10.0, walk_offset_min: 0, walk_pace: WalkPace::Normal,
            hub_walks: HashMap::new(), min_dep_min: 700, max_dep_min: 800,
        };
        let res = query_resilient_routes(&tt, &model, &live, &params);
        let canceled: Vec<&ResilientItinerary> = res.itineraries.iter().filter(|it| it.is_canceled).collect();

        // (a) S2 -> S5_CAN -> ICE11 backtracking through Mannheim Hbf MUST be rejected
        assert!(
            !canceled.iter().any(|it| it.legs.iter().any(|l| l.trip_id == "rv:S5_CAN")),
            "Passthrough backtracking S2->S5->ICE11 must be rejected: {:?}",
            canceled.iter().map(|i| &i.id).collect::<Vec<_>>()
        );
        // (b) Dominated canceled route (12:15 -> 14:50) MUST be pruned because active RE2 (12:19 -> 14:40) dominates it
        assert!(
            !canceled.iter().any(|it| it.legs[0].trip_id == "rv:DOM_CAN"),
            "Dominated canceled route rv:DOM_CAN must be pruned"
        );
        // (c) Non-dominated earlier/faster canceled departure (12:11 -> 14:10) MUST still surface
        assert!(
            canceled.iter().any(|it| it.legs[0].trip_id == "rv:FAST_CAN"),
            "Non-dominated faster canceled route rv:FAST_CAN must surface"
        );

        // (d) Cross-zone hub footpath (b_hub != cur_hub) + multi-stop same-hub S-Bahn segment:
        // 1) Same-hub multi-stop canceled prefix: SCH(0) -> MA(1, hub 1) -> MA_TIEF(4, hub 1) -> DST(3) MUST be allowed.
        // 2) Canceled prefix SCH(0) -> MA(1, hub 1) -> cross-zone footpath MA(1)->MA_OST(5, hub 5) ->
        //    onward leg MA_OST(5) -> MID_HUB(6) -> MA_OST_2(7, hub 5) -> DST(3) MUST be rejected by trace_onward_sched.
        let mut st_ma_tief = mk_st(4, "MA_TIEF");
        st_ma_tief.hub_id = 1; // shares hub 1 with Mannheim Hbf
        let st_ma_ost = mk_st(5, "MA_OST"); // hub 5 (cross-zone footpath target)
        let st_mid = mk_st(6, "MID_HUB"); // hub 6
        let mut st_ma_ost_2 = mk_st(7, "MA_OST_2");
        st_ma_ost_2.hub_id = 5; // shares hub 5 with MA_OST, no footpath from MA(1)
        let mut gmap2 = HashMap::new();
        for (i, id) in ["SCH", "MA", "ARENA", "DST", "MA_TIEF", "MA_OST", "MID_HUB", "MA_OST_2"].iter().enumerate() {
            gmap2.insert((*id).to_string(), i as u32);
        }
        let trips2 = vec![
            // Same-hub multi-stop canceled prefix: SCH(0) -> MA(1) -> MA_TIEF(4, same hub 1) -> DST(3)
            Trip {
                idx: 0, internal_id: "rv:SAME_HUB_CAN".into(), raw_trip_id: "SHC".into(), feed: "rv".into(),
                route_short: "S1".into(), train_cat: "S".into(), line_clean: "S1".into(),
                is_long_distance: false, service_day_offset: 0,
                stop_indices: vec![0, 1, 4, 3], stop_coords: vec![(49.45, 8.45); 4],
                stop_child_ids: vec!["SCH".into(), "MA".into(), "MA_TIEF".into(), "DST".into()],
                arr_mins: vec![710, 720, 722, 810], dep_mins: vec![710, 721, 723, 810],
                next_corridor_dep_gap_mins: vec![60; 4], dists: vec![dz.clone(); 4],
            },
            // Canceled Leg 0: SCH(0) -> MA(1)
            Trip {
                idx: 1, internal_id: "rv:LEG0_CAN".into(), raw_trip_id: "L0C".into(), feed: "rv".into(),
                route_short: "RE1".into(), train_cat: "RE".into(), line_clean: "RE1".into(),
                is_long_distance: false, service_day_offset: 0,
                stop_indices: vec![0, 1], stop_coords: vec![(49.45, 8.45); 2],
                stop_child_ids: vec!["SCH".into(), "MA".into()],
                arr_mins: vec![712, 722], dep_mins: vec![712, 722],
                next_corridor_dep_gap_mins: vec![60; 2], dists: vec![dz.clone(); 2],
            },
            // Active onward leg via cross-zone footpath MA(1)->MA_OST(5, hub 5):
            // MA_OST(5) -> MID_HUB(6) -> MA_OST_2(7, hub 5) -> DST(3)
            Trip {
                idx: 2, internal_id: "rv:CZ_LOOP_ONWARD".into(), raw_trip_id: "CZL".into(), feed: "rv".into(),
                route_short: "S9".into(), train_cat: "S".into(), line_clean: "S9".into(),
                is_long_distance: false, service_day_offset: 0,
                stop_indices: vec![5, 6, 7, 3], stop_coords: vec![(49.45, 8.45); 4],
                stop_child_ids: vec!["MA_OST".into(), "MID_HUB".into(), "MA_OST_2".into(), "DST".into()],
                arr_mins: vec![730, 735, 740, 805], dep_mins: vec![730, 736, 741, 805],
                next_corridor_dep_gap_mins: vec![60; 4], dists: vec![dz.clone(); 4],
            },
        ];
        let mut raw_map2 = HashMap::new();
        raw_map2.insert("SHC".into(), vec![0]);
        raw_map2.insert("L0C".into(), vec![1]);
        raw_map2.insert("CZL".into(), vec![2]);
        let conns2 = vec![
            Connection { trip_idx: 0, leg_seq: 0, from_stop: 0, to_stop: 1, dep_min: 710, arr_min: 720, is_long_distance: false },
            Connection { trip_idx: 0, leg_seq: 1, from_stop: 1, to_stop: 4, dep_min: 721, arr_min: 722, is_long_distance: false },
            Connection { trip_idx: 0, leg_seq: 2, from_stop: 4, to_stop: 3, dep_min: 723, arr_min: 810, is_long_distance: false },
            Connection { trip_idx: 1, leg_seq: 0, from_stop: 0, to_stop: 1, dep_min: 712, arr_min: 722, is_long_distance: false },
            Connection { trip_idx: 2, leg_seq: 0, from_stop: 5, to_stop: 6, dep_min: 730, arr_min: 735, is_long_distance: false },
            Connection { trip_idx: 2, leg_seq: 1, from_stop: 6, to_stop: 7, dep_min: 736, arr_min: 740, is_long_distance: false },
            Connection { trip_idx: 2, leg_seq: 2, from_stop: 7, to_stop: 3, dep_min: 741, arr_min: 805, is_long_distance: false },
        ];
        let mut fps2 = vec![vec![]; 8];
        fps2[1].push(crate::gtfs::Footpath {
            to_stop: 5, walk_min: 4, floor_min: 2, is_curated: false, note: None,
            from_label: None, to_label: None, hub_label: None,
        });
        let mut tt2 = DayTimetable {
            date_str: "2026-12-16".into(), is_weekend: false,
            stations: vec![
                mk_st(0, "Schifferstadt"), mk_st(1, "Mannheim Hbf"), mk_st(2, "Mannheim ARENA"),
                mk_st(3, "Dest"), st_ma_tief, st_ma_ost, st_mid, st_ma_ost_2,
            ],
            hubs: vec![], footpaths: fps2, gtfs_id_to_station: gmap2,
            trips: trips2, raw_trip_to_indices: raw_map2, connections: conns2,
            static_fwd_all: vec![], static_bwd_all: vec![], static_fwd_reg: vec![], static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(), hub_platforms_cfg: Default::default(), kopfbahnhof_keys: Default::default(),
        };
        tt2.build_static_adjacencies();
        let mut live2 = LiveOverlay { date_str: "2026-12-16".into(), ..Default::default() };
        live2.by_trip_idx.insert(0u32, TripLiveStatus {
            delay_min: None, canceled: true, is_simulated: false, source: "test".into(),
            stop_arr_delays: HashMap::new(), stop_dep_delays: HashMap::new(), skipped_stops: HashSet::new(),
        });
        live2.by_trip_idx.insert(1u32, TripLiveStatus {
            delay_min: None, canceled: true, is_simulated: false, source: "test".into(),
            stop_arr_delays: HashMap::new(), stop_dep_delays: HashMap::new(), skipped_stops: HashSet::new(),
        });
        let res2 = query_resilient_routes(&tt2, &model, &live2, &params);
        let canceled2: Vec<&ResilientItinerary> = res2.itineraries.iter().filter(|it| it.is_canceled).collect();
        assert!(
            canceled2.iter().any(|it| it.legs[0].trip_id == "rv:SAME_HUB_CAN"),
            "Same-hub multi-stop S-Bahn segment must be allowed: {:?}",
            canceled2.iter().map(|i| &i.id).collect::<Vec<_>>()
        );
        assert!(
            !canceled2.iter().any(|it| it.legs.iter().any(|l| l.trip_id == "rv:CZ_LOOP_ONWARD")),
            "Cross-zone footpath leg leaving and returning to b_hub must be rejected"
        );
    }

    #[test]
    fn test_recover_canceled_exposes_expected_delay_on_non_canceled_legs() {
        use crate::gtfs::{Station, Trip};

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");
        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let dz = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };

        let mk_st = |idx: u32, id: &str| Station {
            idx,
            gtfs_id: id.into(),
            name: id.into(),
            raw_name: id.into(),
            norm_name: id.to_lowercase(),
            station_key: Some(id.to_lowercase()),
            hub_id: idx,
            hub_name: id.into(),
            zone_label: None,
            lat: 49.45 + 0.01 * (idx as f64),
            lon: 8.45,
            daily_departures: 100,
            min_transfer_min: 4,
            floor_transfer_min: 2,
            rho: 0.1,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let mut gmap = HashMap::new();
        for (i, id) in ["SCH", "MA", "DST"].iter().enumerate() {
            gmap.insert((*id).to_string(), i as u32);
        }
        let trips = vec![
            Trip {
                idx: 0, internal_id: "rv:LEG0_CAN".into(), raw_trip_id: "L0C".into(), feed: "rv".into(),
                route_short: "RE1".into(), train_cat: "RE".into(), line_clean: "RE1".into(),
                is_long_distance: false, service_day_offset: 0,
                stop_indices: vec![0, 1], stop_coords: vec![(49.45, 8.45); 2],
                stop_child_ids: vec!["SCH".into(), "MA".into()],
                arr_mins: vec![712, 722], dep_mins: vec![712, 722],
                next_corridor_dep_gap_mins: vec![60; 2], dists: vec![dz.clone(); 2],
            },
            Trip {
                idx: 1, internal_id: "fv:ONWARD_OK".into(), raw_trip_id: "ONW".into(), feed: "fv".into(),
                route_short: "ICE 11".into(), train_cat: "ICE".into(), line_clean: "ICE11".into(),
                is_long_distance: true, service_day_offset: 0,
                stop_indices: vec![1, 2], stop_coords: vec![(49.46, 8.45); 2],
                stop_child_ids: vec!["MA".into(), "DST".into()],
                arr_mins: vec![735, 800], dep_mins: vec![735, 800],
                next_corridor_dep_gap_mins: vec![60; 2], dists: vec![dz.clone(); 2],
            },
        ];
        let mut raw_map = HashMap::new();
        raw_map.insert("L0C".into(), vec![0]);
        raw_map.insert("ONW".into(), vec![1]);
        let connections = vec![
            Connection { trip_idx: 0, leg_seq: 0, from_stop: 0, to_stop: 1, dep_min: 712, arr_min: 722, is_long_distance: false },
            Connection { trip_idx: 1, leg_seq: 0, from_stop: 1, to_stop: 2, dep_min: 735, arr_min: 800, is_long_distance: true },
        ];
        let mut tt = DayTimetable {
            date_str: "2026-12-16".into(), is_weekend: false,
            stations: vec![mk_st(0, "Schifferstadt"), mk_st(1, "Mannheim Hbf"), mk_st(2, "Dest")],
            hubs: vec![], footpaths: vec![vec![]; 3], gtfs_id_to_station: gmap,
            trips, raw_trip_to_indices: raw_map, connections,
            static_fwd_all: vec![], static_bwd_all: vec![], static_fwd_reg: vec![], static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(), hub_platforms_cfg: Default::default(), kopfbahnhof_keys: Default::default(),
        };
        tt.build_static_adjacencies();

        let mut live = LiveOverlay { date_str: "2026-12-16".into(), ..Default::default() };
        live.by_trip_idx.insert(
            0u32,
            TripLiveStatus {
                delay_min: None, canceled: true, is_simulated: false, source: "test".into(),
                stop_arr_delays: HashMap::new(), stop_dep_delays: HashMap::new(), skipped_stops: HashSet::new(),
            },
        );
        let mut onward_arr = HashMap::new();
        onward_arr.insert(2u32, 18);
        live.by_trip_idx.insert(
            1u32,
            TripLiveStatus {
                delay_min: Some(18), canceled: false, is_simulated: false, source: "test".into(),
                stop_arr_delays: onward_arr, stop_dep_delays: HashMap::new(), skipped_stops: HashSet::new(),
            },
        );
        let params = QueryParams {
            origin_idx: 0, dest_idx: 2, origin_nodes: vec![0], dest_nodes: vec![2],
            origin_label: None, dest_label: None, max_transfers: 2, mode: TicketMode::Flex,
            deadline_min: None, risk_profile: RiskProfile::Balanced, theta: 0.025,
            miss_penalty_min: 10.0, walk_offset_min: 0, walk_pace: WalkPace::Normal,
            hub_walks: HashMap::new(), min_dep_min: 700, max_dep_min: 800,
        };
        let res = query_resilient_routes(&tt, &model, &live, &params);
        let leg1_can = res
            .itineraries
            .iter()
            .find(|it| it.is_canceled && it.legs.len() == 2 && it.legs[0].trip_id == "rv:LEG0_CAN")
            .expect("rv:LEG0_CAN + fv:ONWARD_OK canceled itinerary should surface");
        assert!(leg1_can.legs[0].live_canceled);
        assert_eq!(leg1_can.legs[0].expected_arr_delay_min, 0.0);
        assert!(!leg1_can.legs[1].live_canceled);
        assert!(
            leg1_can.legs[1].expected_arr_delay_min >= 15.0,
            "non-canceled leg in canceled itinerary should expose expected_arr_delay_min >= 15.0, got {}",
            leg1_can.legs[1].expected_arr_delay_min
        );
        assert!(leg1_can.legs[1].p_delay_gt15 > 0.5);
    }

    #[test]
    fn test_trace_fallback_legs_blocks_origin_hub_loop_and_non_causal_time_travel() {
        use crate::gtfs::{Station, Trip};

        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let dz = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };

        let mk_st = |idx: u32, id: &str, hub_id: u32| Station {
            idx,
            gtfs_id: id.into(),
            name: id.into(),
            raw_name: id.into(),
            norm_name: id.to_lowercase(),
            station_key: Some(id.to_lowercase()),
            hub_id,
            hub_name: format!("H{}", hub_id),
            zone_label: None,
            lat: 52.52 + 0.01 * (idx as f64),
            lon: 13.37,
            daily_departures: 100,
            min_transfer_min: 4,
            floor_transfer_min: 2,
            rho: 0.1,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let stations = vec![
            mk_st(0, "BLN", 0), // origin hub
            mk_st(1, "GSB", 1),
            mk_st(2, "NBF", 2),
            mk_st(3, "DST", 3),
        ];
        let mut gmap = HashMap::new();
        for (i, id) in ["BLN", "GSB", "NBF", "DST"].iter().enumerate() {
            gmap.insert((*id).to_string(), i as u32);
        }
        let trips = vec![
            // Trip 0: BLN (1007) -> GSB (1012)
            Trip {
                idx: 0, internal_id: "rv:T0".into(), raw_trip_id: "T0".into(), feed: "rv".into(),
                route_short: "S15".into(), train_cat: "S".into(), line_clean: "S15".into(),
                is_long_distance: false, service_day_offset: 0,
                stop_indices: vec![0, 1], stop_coords: vec![(52.52, 13.37); 2],
                stop_child_ids: vec!["BLN".into(), "GSB".into()],
                arr_mins: vec![1007, 1012], dep_mins: vec![1007, 1012],
                next_corridor_dep_gap_mins: vec![20; 2], dists: vec![dz.clone(); 2],
            },
            // Trip 1: GSB (970) -> NBF (974), with +57m live dep delay at GSB and stale +1m arr at NBF
            Trip {
                idx: 1, internal_id: "rv:T1".into(), raw_trip_id: "T1".into(), feed: "rv".into(),
                route_short: "S2".into(), train_cat: "S".into(), line_clean: "S2".into(),
                is_long_distance: false, service_day_offset: 0,
                stop_indices: vec![1, 2], stop_coords: vec![(52.53, 13.37); 2],
                stop_child_ids: vec!["GSB".into(), "NBF".into()],
                arr_mins: vec![970, 974], dep_mins: vec![970, 974],
                next_corridor_dep_gap_mins: vec![20; 2], dists: vec![dz.clone(); 2],
            },
            // Trip 2: GSB (1018) -> BLN (1024) looping back to origin hub 0
            Trip {
                idx: 2, internal_id: "rv:LOOP".into(), raw_trip_id: "LOOP".into(), feed: "rv".into(),
                route_short: "S1".into(), train_cat: "S".into(), line_clean: "S1".into(),
                is_long_distance: false, service_day_offset: 0,
                stop_indices: vec![1, 0], stop_coords: vec![(52.53, 13.37); 2],
                stop_child_ids: vec!["GSB".into(), "BLN".into()],
                arr_mins: vec![1018, 1024], dep_mins: vec![1018, 1024],
                next_corridor_dep_gap_mins: vec![20; 2], dists: vec![dz.clone(); 2],
            },
            // Trip 3: NBF (985) -> DST (1050) — earlier than Trip 1's causal arrival (970+57+1=1028)!
            Trip {
                idx: 3, internal_id: "rv:FAST".into(), raw_trip_id: "FAST".into(), feed: "rv".into(),
                route_short: "S2".into(), train_cat: "S".into(), line_clean: "S2".into(),
                is_long_distance: false, service_day_offset: 0,
                stop_indices: vec![2, 3], stop_coords: vec![(52.54, 13.37); 2],
                stop_child_ids: vec!["NBF".into(), "DST".into()],
                arr_mins: vec![985, 1050], dep_mins: vec![985, 1050],
                next_corridor_dep_gap_mins: vec![20; 2], dists: vec![dz.clone(); 2],
            },
        ];
        let mut raw_map = HashMap::new();
        raw_map.insert("T0".into(), vec![0]);
        raw_map.insert("T1".into(), vec![1]);
        raw_map.insert("LOOP".into(), vec![2]);
        raw_map.insert("FAST".into(), vec![3]);
        let tt = DayTimetable {
            date_str: "2026-12-17".into(), is_weekend: false,
            stations, hubs: vec![], footpaths: vec![vec![]; 4], gtfs_id_to_station: gmap,
            trips, raw_trip_to_indices: raw_map, connections: vec![],
            static_fwd_all: vec![], static_bwd_all: vec![], static_fwd_reg: vec![], static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(), hub_platforms_cfg: Default::default(), kopfbahnhof_keys: Default::default(),
        };

        let mut live = LiveOverlay { date_str: "2026-12-17".into(), ..Default::default() };
        live.by_trip_idx.insert(
            1u32,
            TripLiveStatus {
                delay_min: None, canceled: false, is_simulated: false, source: "test".into(),
                stop_arr_delays: HashMap::from([(2u32, 1)]),
                stop_dep_delays: HashMap::from([(1u32, 57)]),
                skipped_stops: HashSet::new(),
            },
        );
        let slot = vec![u32::MAX, 0, u32::MAX, u32::MAX];
        let dist_vec = vec![vec![(dz.clone(), None, false, None), (dz.clone(), Some(1), false, None)]];

        let pe_loop = ProfileEntry {
            dep_min: 1018, sched_arr: 1024, expected_arr: 1024.0, entropic_arr: 1024.0,
            sota_prob: 1.0, trip_idx: 2, board_leg: 0, alight_leg: 1, rem_rounds: 0,
        };
        let pe_t1 = ProfileEntry {
            dep_min: 970, sched_arr: 1050, expected_arr: 1050.0, entropic_arr: 1050.0,
            sota_prob: 1.0, trip_idx: 1, board_leg: 0, alight_leg: 1, rem_rounds: 1,
        };
        let pe_fast = ProfileEntry {
            dep_min: 985, sched_arr: 1050, expected_arr: 1050.0, entropic_arr: 1050.0,
            sota_prob: 1.0, trip_idx: 3, board_leg: 0, alight_leg: 1, rem_rounds: 0,
        };
        let mut stop_profiles = vec![vec![Vec::new(); 4]; 3];
        stop_profiles[1][1] = vec![pe_loop];
        stop_profiles[0][2] = vec![pe_fast];
        let alight_profiles = vec![vec![Vec::new(); 4]; 3];
        let is_dest = vec![false, false, false, true];
        let params = QueryParams {
            origin_idx: 0, dest_idx: 3, origin_nodes: vec![0], dest_nodes: vec![3],
            origin_label: None, dest_label: None, max_transfers: 2, mode: TicketMode::Flex,
            deadline_min: None, risk_profile: RiskProfile::Balanced, theta: 0.025,
            miss_penalty_min: 10.0, walk_offset_min: 0, walk_pace: WalkPace::Normal,
            hub_walks: HashMap::new(), min_dep_min: 900, max_dep_min: 1100,
        };

        // 1) T0 (BLN -> GSB) must NOT trace into LOOP (GSB -> BLN) returning to origin hub 0.
        let start_t0 = ProfileEntry {
            dep_min: 1007, sched_arr: 1024, expected_arr: 1024.0, entropic_arr: 1024.0,
            sota_prob: 1.0, trip_idx: 0, board_leg: 0, alight_leg: 1, rem_rounds: 2,
        };
        let legs_loop = trace_fallback_legs(
            &tt, &live, &slot, &dist_vec, &stop_profiles, &alight_profiles, &[], &[], 2, &start_t0, &is_dest, &params,
        );
        assert_eq!(legs_loop.len(), 1, "Must stop before looping back to origin hub BLN");

        // 2) T1 (dep=970+57=1027 at GSB) must NOT time-travel into FAST (dep=985 at NBF).
        let legs_causal = trace_fallback_legs(
            &tt, &live, &slot, &dist_vec, &stop_profiles, &alight_profiles, &[], &[], 1, &pe_t1, &is_dest, &params,
        );
        assert_eq!(legs_causal.len(), 1, "Non-causal arr=975 < dep=1027 must not catch dep=985");
    }
}

