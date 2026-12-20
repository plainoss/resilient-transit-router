use crate::delay_model::{norm_cdf, DelayDist, DelayModel};
use crate::gtfs::DayTimetable;
use crate::rtrp::{RtrpEventRecord, RtrpSnapshot};
use chrono::{DateTime, NaiveDate, Timelike, Utc};
use chrono_tz::Europe::Berlin;
use chrono_tz::Tz;
use prost::Message;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

pub const DOOR_HAIRCUT_MIN: f64 = 1.0;
pub const RTRP_MAX_AGE_SECS: i64 = 900;
pub const RTRP_LIVE_CONTRADICTION_MIN: i32 = 4;
pub const OPENBOARDS_MAX_AGE_SECS: i64 = 120;

fn default_ob_max_age_secs() -> i64 {
    OPENBOARDS_MAX_AGE_SECS
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenBoardsOverlayRecord {
    pub eva: String,
    #[serde(default)]
    pub station_key: Option<String>,
    pub cat: String,
    #[serde(default)]
    pub train_num: String,
    pub sched_min: i32,
    #[serde(default)]
    pub delay_min: Option<f64>,
    #[serde(default)]
    pub is_canceled: bool,
    #[serde(default)]
    pub platform_planned: String,
    #[serde(default)]
    pub platform_actual: String,
    #[serde(default)]
    pub time_type: String,
    #[serde(default)]
    pub board: Option<String>,
    pub updated_ts: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenBoardsOverlayRequest {
    pub captured_ts: i64,
    #[serde(default = "default_ob_max_age_secs")]
    pub max_age_secs: i64,
    #[serde(default)]
    pub source: Option<String>,
    pub records: Vec<OpenBoardsOverlayRecord>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct OpenBoardsMergeStats {
    pub effective_max_age_secs: i64,
    pub accepted_fresh: usize,
    pub rejected_stale: usize,
    pub rejected_invalid: usize,
    pub matched_stops: usize,
    pub updated_delays: usize,
    pub updated_platforms: usize,
    pub added_cancels: usize,
    pub filled_missing_trips: usize,
}

fn norm_ob_eva(raw: &str) -> String {
    let t = raw.trim().trim_start_matches('0');
    if t.is_empty() && raw.trim().contains('0') {
        "0".to_string()
    } else {
        t.to_string()
    }
}

fn norm_ob_train_num(raw: &str) -> String {
    let s = raw.trim();
    if s.is_empty() {
        return String::new();
    }
    if s.bytes().all(|b| b.is_ascii_digit()) {
        let stripped = s.trim_start_matches('0');
        if stripped.is_empty() {
            "0".to_string()
        } else {
            stripped.to_string()
        }
    } else {
        s.to_string()
    }
}

fn norm_ob_cat(raw: &str) -> String {
    let c = raw.trim().to_ascii_uppercase();
    match c.as_str() {
        "ICE" | "ECE" | "TGV" | "EST" | "ES" | "RJ" | "RJX" => "ICE".to_string(),
        "IC" | "EC" | "EN" | "NJ" | "FLX" | "D" | "ICN" | "BTE" | "EUR" | "THA" => "IC".to_string(),
        "RE" | "IRE" | "MEX" | "FEX" | "RRX" | "NX" | "OE" | "ODE" | "VIA" | "ARV" | "WFB"
        | "VLX" | "ENO" | "ALX" | "HEX" => "RE".to_string(),
        "S" | "BSB" | "STB" | "SBH" | "MDS" | "AVG" | "RS" => "S".to_string(),
        "RB" | "NWB" | "HLB" | "ERB" | "TR" | "ABR" | "SWE" | "RT" | "ME" | "CAN" | "BRB"
        | "AG" | "ERX" | "RRB" | "EB" | "MRB" | "NEB" | "NBE" | "STN" | "AKN" | "EVB" | "BOB"
        | "OPB" | "VBG" | "TLX" | "WBA" | "PRE" | "KTB" | "SAB" | "HZF" | "HZL" => "RB".to_string(),
        _ if c.starts_with('S') && c.len() > 1 && c.as_bytes()[1].is_ascii_digit() => "S".to_string(),
        _ if c.starts_with("RE") && (c.len() == 2 || c.as_bytes()[2].is_ascii_digit()) => "RE".to_string(),
        _ if c.starts_with("RB") && (c.len() == 2 || c.as_bytes()[2].is_ascii_digit()) => "RB".to_string(),
        _ => c,
    }
}

fn trailing_digits_norm(s: &str) -> Option<String> {
    let trimmed = s.trim_end();
    if trimmed.is_empty() {
        return None;
    }
    let start = trimmed
        .char_indices()
        .rfind(|(_, c)| !c.is_ascii_digit())
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(0);
    if start >= trimmed.len() {
        return None;
    }
    let digits = &trimmed[start..];
    if digits.is_empty() {
        return None;
    }
    Some(norm_ob_train_num(digits))
}

fn extract_eva_from_gtfs_id(gtfs_id: &str) -> Option<String> {
    let base = gtfs_id.split("::").next().unwrap_or(gtfs_id).trim();
    if base.len() >= 6 && base.bytes().all(|b| b.is_ascii_digit()) {
        Some(norm_ob_eva(base))
    } else {
        None
    }
}

fn trip_train_num_norm(trip: &crate::gtfs::Trip) -> Option<String> {
    trailing_digits_norm(&trip.raw_trip_id).or_else(|| {
        if trip.is_long_distance {
            trailing_digits_norm(&trip.line_clean)
                .or_else(|| trailing_digits_norm(&trip.route_short))
        } else {
            None
        }
    })
}

fn ob_cats_compatible(trip_cat: &str, rec_cat: &str) -> bool {
    let tc = norm_ob_cat(trip_cat);
    let rc = norm_ob_cat(rec_cat);
    if tc == rc {
        return true;
    }
    matches!((tc.as_str(), rc.as_str()), ("RE", "RB") | ("RB", "RE"))
}

#[derive(Debug, Clone, Copy)]
pub struct LiveDepForecast {
    pub raw_delay_min: i32,
    pub is_stop_specific: bool,
    pub horizon_min: f64,
    pub mean_delay_min: f64,
    pub sigma_dep_min: f64,
}

#[inline]
pub fn analytical_dep_catch_prob(
    t_ready: f64,
    sched_dep_min: i32,
    mean_dep_delay: f64,
    dep_sigma: f64,
) -> f64 {
    if t_ready <= sched_dep_min as f64 {
        return 1.0;
    }
    let z = (t_ready + DOOR_HAIRCUT_MIN - (sched_dep_min as f64 + mean_dep_delay))
        / dep_sigma.max(0.5);
    (1.0 - norm_cdf(z)).clamp(0.0, 1.0)
}

#[inline]
pub fn berlin_now() -> DateTime<Tz> {
    Utc::now().with_timezone(&Berlin)
}

#[inline]
pub fn berlin_today() -> NaiveDate {
    berlin_now().date_naive()
}

#[inline]
pub fn utc_ts_to_berlin(ts: i64) -> Option<DateTime<Tz>> {
    DateTime::<Utc>::from_timestamp(ts, 0).map(|dt| dt.with_timezone(&Berlin))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimOverride {
    pub trip_id: String,
    pub delay_min: i32,
    pub canceled: bool,
}

/// Parse `sim=<trip_id>:<delay_min|cancel>` (comma-separated for multiple overrides).
/// Uses `rsplit_once(':')` so trip IDs containing `:` (e.g. `rv:hkrb`, `fv:123+1`) parse cleanly.
pub fn parse_sim_overrides(raw: Option<&str>) -> Result<Vec<SimOverride>, String> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for part in raw.split(',') {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }
        let Some((trip_id, action)) = token.rsplit_once(':') else {
            return Err(format!(
                "Invalid sim entry '{token}' (expected <trip_id>:<delay_min|cancel>)"
            ));
        };
        let trip_id = trip_id.trim();
        if trip_id.is_empty() {
            return Err(format!("Invalid sim entry '{token}': empty trip_id"));
        }
        let action_norm = action.trim().to_ascii_lowercase();
        if action_norm == "cancel" {
            out.push(SimOverride {
                trip_id: trip_id.to_string(),
                delay_min: 0,
                canceled: true,
            });
        } else {
            let delay_min = action_norm.parse::<i32>().map_err(|_| {
                format!(
                    "Invalid sim action '{}' for trip '{}' (expected non-negative integer minutes or 'cancel')",
                    action.trim(),
                    trip_id
                )
            })?;
            if !(0..=1440).contains(&delay_min) {
                return Err(format!(
                    "Invalid sim delay {} for trip '{}' (expected 0..=1440 minutes)",
                    delay_min, trip_id
                ));
            }
            out.push(SimOverride {
                trip_id: trip_id.to_string(),
                delay_min,
                canceled: false,
            });
        }
    }
    Ok(out)
}

// Manual GTFS-Realtime v2 protobuf definitions (zero external protoc needed).
#[derive(Clone, PartialEq, Message)]
pub struct FeedMessage {
    #[prost(message, required, tag = "1")]
    pub header: FeedHeader,
    #[prost(message, repeated, tag = "2")]
    pub entity: Vec<FeedEntity>,
}

#[derive(Clone, PartialEq, Message)]
pub struct FeedHeader {
    #[prost(string, required, tag = "1")]
    pub gtfs_realtime_version: String,
    #[prost(int32, optional, tag = "2")]
    pub incrementality: Option<i32>,
    #[prost(uint64, optional, tag = "3")]
    pub timestamp: Option<u64>,
}

#[derive(Clone, PartialEq, Message)]
pub struct FeedEntity {
    #[prost(string, required, tag = "1")]
    pub id: String,
    #[prost(bool, optional, tag = "2")]
    pub is_deleted: Option<bool>,
    #[prost(message, optional, tag = "3")]
    pub trip_update: Option<TripUpdate>,
}

#[derive(Clone, PartialEq, Message)]
pub struct TripUpdate {
    #[prost(message, required, tag = "1")]
    pub trip: TripDescriptor,
    #[prost(message, repeated, tag = "2")]
    pub stop_time_update: Vec<StopTimeUpdate>,
    #[prost(uint64, optional, tag = "4")]
    pub timestamp: Option<u64>,
    #[prost(int32, optional, tag = "5")]
    pub delay: Option<i32>,
}

#[derive(Clone, PartialEq, Message)]
pub struct TripDescriptor {
    #[prost(string, optional, tag = "1")]
    pub trip_id: Option<String>,
    #[prost(string, optional, tag = "2")]
    pub start_time: Option<String>,
    #[prost(string, optional, tag = "3")]
    pub start_date: Option<String>,
    #[prost(int32, optional, tag = "4")]
    pub schedule_relationship: Option<i32>,
    #[prost(string, optional, tag = "5")]
    pub route_id: Option<String>,
}

#[derive(Clone, PartialEq, Message)]
pub struct StopTimeUpdate {
    #[prost(uint32, optional, tag = "1")]
    pub stop_sequence: Option<u32>,
    #[prost(message, optional, tag = "2")]
    pub arrival: Option<StopTimeEvent>,
    #[prost(message, optional, tag = "3")]
    pub departure: Option<StopTimeEvent>,
    #[prost(string, optional, tag = "4")]
    pub stop_id: Option<String>,
    #[prost(int32, optional, tag = "5")]
    pub schedule_relationship: Option<i32>,
}

#[derive(Clone, PartialEq, Message)]
pub struct StopTimeEvent {
    #[prost(int32, optional, tag = "1")]
    pub delay: Option<i32>,
    #[prost(int64, optional, tag = "2")]
    pub time: Option<i64>,
    #[prost(int32, optional, tag = "3")]
    pub uncertainty: Option<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TripLiveStatus {
    pub delay_min: Option<i32>,
    pub canceled: bool,
    pub is_simulated: bool,
    pub source: String,
    pub stop_arr_delays: HashMap<u32, i32>, // station_idx -> observed arrival delay_min
    pub stop_dep_delays: HashMap<u32, i32>, // station_idx -> observed departure delay_min
    #[serde(default)]
    pub skipped_stops: HashSet<u32>,        // station_idx skipped via GTFS-RT SKIPPED=1
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct LiveOverlay {
    #[serde(default)]
    pub date_str: String,
    pub feed_timestamp: Option<u64>,
    #[serde(skip)]
    pub feed_local_date: Option<String>,
    #[serde(skip)]
    pub feed_local_min: Option<i32>,
    pub total_entities: usize,
    pub matched_trips: usize,
    pub delayed_trips: usize,
    pub canceled_trips: usize,
    pub last_refresh_source: String,
    #[serde(skip)]
    pub by_trip_idx: HashMap<u32, TripLiveStatus>,
    pub simulated_trip_ids: Vec<String>,
    #[serde(skip)]
    pub rtrp: Option<Arc<Option<RtrpSnapshot>>>,
    #[serde(skip)]
    pub reference_now_ts: Option<i64>,
    #[serde(skip)]
    pub feeds_generation: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub openboards_overlay_ts: Option<i64>,
    #[serde(default)]
    pub openboards_matched_stops: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub openboards_source: Option<String>,
    #[serde(skip)]
    pub ob_stop_platforms: HashMap<(u32, u32), String>,
    #[serde(skip)]
    pub ob_stop_sources: HashMap<(u32, u32), String>,
    #[serde(skip)]
    pub ob_stop_delay_submin: HashMap<(u32, u32), f64>,
}

#[inline]
pub fn rtrp_applies_to_date(snap: &RtrpSnapshot, date_str: &str) -> bool {
    if snap.snapshot_ts < 1_000_000_000 {
        return true;
    }
    let snap_match = utc_ts_to_berlin(snap.snapshot_ts)
        .is_some_and(|dt| dt.format("%Y-%m-%d").to_string() == date_str);
    let hor_match = utc_ts_to_berlin(snap.horizon_end_ts)
        .is_some_and(|dt| dt.format("%Y-%m-%d").to_string() == date_str);
    snap_match || hor_match
}

#[inline]
pub fn is_rtrp_snapshot_fresh_at(
    snap: &RtrpSnapshot,
    feed_timestamp: Option<u64>,
    reference_now_ts: i64,
) -> bool {
    if let Some(fts) = feed_timestamp {
        if snap.snapshot_ts > 0 {
            return (fts as i64) - snap.snapshot_ts <= RTRP_MAX_AGE_SECS;
        }
    } else if snap.snapshot_ts >= 1_700_000_000 {
        return reference_now_ts - snap.snapshot_ts <= RTRP_MAX_AGE_SECS;
    }
    true
}

#[inline]
pub fn is_rtrp_snapshot_fresh(snap: &RtrpSnapshot, feed_timestamp: Option<u64>) -> bool {
    is_rtrp_snapshot_fresh_at(snap, feed_timestamp, Utc::now().timestamp())
}

#[inline]
pub fn rtrp_event_contradicts_live(ev: &RtrpEventRecord, live_obs_min: Option<i32>) -> bool {
    let Some(raw) = live_obs_min else {
        return false;
    };
    let d_live = raw.max(0);
    if let Some(d_snap) = ev.d_obs() {
        let d_snap_pos = d_snap.max(0);
        if d_live == 0 && d_snap_pos >= RTRP_LIVE_CONTRADICTION_MIN {
            return true;
        }
        if (d_live - d_snap_pos).abs() >= 45 {
            return true;
        }
        return false;
    }
    if d_live >= RTRP_LIVE_CONTRADICTION_MIN && ev.expected_delay_min() + 3.0 < d_live as f64 {
        return true;
    }
    false
}

/// Rejects an imminent/elapsed (`horizon_min <= 5`) RTRP event whose predicted delay diverges
/// sharply (`>= 10m`) from near-on-time live telemetry (`d_live <= 2m`), e.g. from a pruned origin ghost.
/// Minutes until `event_min` relative to `feed_timestamp` in Europe/Berlin time (`None` if date mismatches or timestamp absent).
#[inline]
pub fn horizon_to_stop_min_from_ts(
    timetable: &DayTimetable,
    feed_timestamp: Option<u64>,
    event_min: i32,
) -> Option<f64> {
    let ts = feed_timestamp?;
    let dt = utc_ts_to_berlin(ts as i64)?;
    if dt.format("%Y-%m-%d").to_string() != timetable.date_str {
        return None;
    }
    let now_min = (dt.hour() * 60 + dt.minute()) as i32;
    Some((event_min - now_min).max(0) as f64)
}

#[inline]
pub fn rtrp_event_contradicts_imminent_live(
    ev: &RtrpEventRecord,
    live_obs_min: Option<i32>,
    horizon_min: Option<f64>,
) -> bool {
    if rtrp_event_contradicts_live(ev, live_obs_min) {
        return true;
    }
    if horizon_min.is_some_and(|h| h <= 5.0) {
        if let Some(raw) = live_obs_min {
            let d_live = raw.max(0);
            if d_live <= 2 && ev.expected_delay_min() - (d_live as f64) >= 10.0 {
                return true;
            }
        }
    }
    false
}

/// Signed shift (minutes) to apply to an accepted RTRP event when stop-specific live delay
/// has drifted modestly (`4 <= |d_live - d_snap| < 45`, `d_live > 0`) since the RTRP snapshot.
#[inline]
pub fn rtrp_live_shift_min(ev: &RtrpEventRecord, live_obs_min: Option<i32>) -> f64 {
    let Some(raw) = live_obs_min else {
        return 0.0;
    };
    let d_live = raw.max(0);
    if d_live <= 0 || rtrp_event_contradicts_live(ev, live_obs_min) {
        return 0.0;
    }
    let Some(d_snap) = ev.d_obs() else {
        return 0.0;
    };
    let diff = d_live - d_snap.max(0);
    if diff.abs() >= RTRP_LIVE_CONTRADICTION_MIN {
        diff as f64
    } else {
        0.0
    }
}

#[inline]
pub fn rtrp_event_contradicts_for_event_at(
    timetable: &DayTimetable,
    ev: &RtrpEventRecord,
    live_obs_min: Option<i32>,
    sched_min: i32,
    feed_local_date: Option<&str>,
    feed_local_min: Option<i32>,
    feed_timestamp: Option<u64>,
) -> bool {
    let now_min_opt = if let (Some(fdate), Some(m)) = (feed_local_date, feed_local_min) {
        if fdate == timetable.date_str {
            Some(m)
        } else {
            None
        }
    } else if let Some(ts) = feed_timestamp {
        utc_ts_to_berlin(ts as i64)
            .filter(|dt| dt.format("%Y-%m-%d").to_string() == timetable.date_str)
            .map(|dt| (dt.hour() * 60 + dt.minute()) as i32)
    } else {
        None
    };
    let d_live_opt = live_obs_min.map(|raw| raw.max(0));
    if let (Some(d_live), Some(now_min)) = (d_live_opt, now_min_opt) {
        if now_min > sched_min + d_live + 2
            && (ev.expected_delay_min() - d_live as f64).abs() >= 3.0
        {
            return true;
        }
    }
    let event_min = sched_min + d_live_opt.unwrap_or(0);
    let horizon = now_min_opt.map(|now_min| (event_min - now_min).max(0) as f64);
    rtrp_event_contradicts_imminent_live(ev, live_obs_min, horizon)
}

impl LiveOverlay {
    #[inline]
    pub fn rtrp_snapshot(&self) -> Option<&RtrpSnapshot> {
        self.rtrp.as_deref().and_then(|opt| opt.as_ref())
    }

    #[inline]
    pub fn is_rtrp_fresh_at(&self, snap: &RtrpSnapshot, reference_now_ts: i64) -> bool {
        is_rtrp_snapshot_fresh_at(snap, self.feed_timestamp, reference_now_ts)
    }

    #[inline]
    pub fn is_rtrp_fresh(&self, snap: &RtrpSnapshot) -> bool {
        self.is_rtrp_fresh_at(
            snap,
            self.reference_now_ts
                .unwrap_or_else(|| Utc::now().timestamp()),
        )
    }

    #[inline]
    pub fn fresh_rtrp_snapshot(&self) -> Option<&RtrpSnapshot> {
        self.rtrp_snapshot().filter(|snap| self.is_rtrp_fresh(snap))
    }

    #[inline]
    pub fn rtrp_event_contradicts_live(&self, ev: &RtrpEventRecord, live_obs_min: Option<i32>) -> bool {
        rtrp_event_contradicts_live(ev, live_obs_min)
    }

    #[inline]
    pub fn rtrp_event_contradicts_for_event(
        &self,
        timetable: &DayTimetable,
        ev: &RtrpEventRecord,
        live_obs_min: Option<i32>,
        sched_min: i32,
    ) -> bool {
        rtrp_event_contradicts_for_event_at(
            timetable,
            ev,
            live_obs_min,
            sched_min,
            self.feed_local_date.as_deref(),
            self.feed_local_min,
            self.feed_timestamp,
        )
    }
    pub fn decode_gtfs_rt_bytes(
        bytes: &[u8],
        timetable: &DayTimetable,
        source_label: &str,
    ) -> Result<Self, prost::DecodeError> {
        let feed = FeedMessage::decode(bytes)?;
        let feed_local_dt = feed
            .header
            .timestamp
            .and_then(|ts| utc_ts_to_berlin(ts as i64));
        let feed_date_naive = feed_local_dt.map(|dt| dt.date_naive());
        let feed_local_date = feed_local_dt.map(|dt| dt.format("%Y-%m-%d").to_string());
        let feed_local_min = feed_local_dt.map(|dt| (dt.hour() * 60 + dt.minute()) as i32);
        let parsed_tt_date = NaiveDate::parse_from_str(&timetable.date_str, "%Y-%m-%d").ok();
        let base_date = match (parsed_tt_date, feed_date_naive) {
            (Some(tt_d), Some(fd)) if (tt_d - fd).num_days().abs() <= 1 => Some(tt_d),
            (Some(tt_d), None) => Some(tt_d),
            (_, fd) => fd,
        };
        let target_yyyymmdd = base_date.map(|d| d.format("%Y%m%d").to_string());
        let next_yyyymmdd = base_date
            .and_then(|d| d.succ_opt())
            .map(|nd| nd.format("%Y%m%d").to_string());
        let mut overlay = LiveOverlay {
            date_str: timetable.date_str.clone(),
            feed_timestamp: feed.header.timestamp,
            feed_local_date,
            feed_local_min,
            total_entities: feed.entity.len(),
            matched_trips: 0,
            delayed_trips: 0,
            canceled_trips: 0,
            last_refresh_source: source_label.to_string(),
            by_trip_idx: HashMap::new(),
            simulated_trip_ids: Vec::new(),
            rtrp: None,
            reference_now_ts: None,
            feeds_generation: 0,
            openboards_overlay_ts: None,
            openboards_matched_stops: 0,
            openboards_source: None,
            ob_stop_platforms: HashMap::new(),
            ob_stop_sources: HashMap::new(),
            ob_stop_delay_submin: HashMap::new(),
        };

        for ent in feed.entity {
            if ent.is_deleted.unwrap_or(false) {
                continue;
            }
            let Some(tu) = ent.trip_update else {
                continue;
            };
            let target_day_offset = match tu.trip.start_date.as_deref() {
                Some(sd) if !sd.is_empty() => {
                    if target_yyyymmdd.as_deref() == Some(sd) {
                        0
                    } else if next_yyyymmdd.as_deref() == Some(sd) {
                        1440
                    } else {
                        continue;
                    }
                }
                _ => 0,
            };
            let Some(raw_tid) = tu.trip.trip_id.as_deref() else {
                continue;
            };
            let Some(indices) = timetable.raw_trip_to_indices.get(raw_tid) else {
                continue;
            };

            let trip_canceled = tu.trip.schedule_relationship == Some(3);
            let trip_delay_min = tu.delay.map(|s| (s as f64 / 60.0).round() as i32);
            let mut stop_arr_delays: HashMap<u32, i32> = HashMap::new();
            let mut stop_dep_delays: HashMap<u32, i32> = HashMap::new();
            let mut skipped_stops: HashSet<u32> = HashSet::new();

            for stu in &tu.stop_time_update {
                let Some(sid) = stu.stop_id.as_deref() else {
                    continue;
                };
                let Some(&st_idx) = timetable.gtfs_id_to_station.get(sid) else {
                    continue;
                };
                if stu.schedule_relationship == Some(1) {
                    skipped_stops.insert(st_idx);
                    continue;
                }
                if let Some(sec) = stu.arrival.as_ref().and_then(|a| a.delay) {
                    let dm = (sec as f64 / 60.0).round() as i32;
                    stop_arr_delays.insert(st_idx, dm);
                }
                if let Some(sec) = stu.departure.as_ref().and_then(|d| d.delay) {
                    let dm = (sec as f64 / 60.0).round() as i32;
                    stop_dep_delays.insert(st_idx, dm);
                }
            }

            if !trip_canceled
                && trip_delay_min.is_none()
                && stop_arr_delays.is_empty()
                && stop_dep_delays.is_empty()
                && skipped_stops.is_empty()
            {
                for &t_idx in indices {
                    if timetable.trips[t_idx as usize].service_day_offset == target_day_offset {
                        overlay.matched_trips += 1;
                    }
                }
                continue;
            }

            let any_pos_delay = trip_delay_min.unwrap_or(0) > 0
                || stop_arr_delays.values().any(|&d| d > 0)
                || stop_dep_delays.values().any(|&d| d > 0);

            for &t_idx in indices {
                let trip = &timetable.trips[t_idx as usize];
                if trip.service_day_offset != target_day_offset {
                    continue;
                }
                overlay.matched_trips += 1;
                if trip_canceled {
                    overlay.canceled_trips += 1;
                } else if any_pos_delay {
                    overlay.delayed_trips += 1;
                }
                overlay.by_trip_idx.insert(
                    t_idx,
                    TripLiveStatus {
                        delay_min: trip_delay_min,
                        canceled: trip_canceled,
                        is_simulated: false,
                        source: source_label.to_string(),
                        stop_arr_delays: stop_arr_delays.clone(),
                        stop_dep_delays: stop_dep_delays.clone(),
                        skipped_stops: skipped_stops.clone(),
                    },
                );
            }
        }
        Ok(overlay)
    }

    pub fn load_from_file(path: &Path, timetable: &DayTimetable) -> Result<Self, Box<dyn std::error::Error>> {
        let bytes = std::fs::read(path)?;
        Ok(Self::decode_gtfs_rt_bytes(&bytes, timetable, "cached:realtime-free.pb")?)
    }

    pub fn apply_sim_overrides(&mut self, timetable: &DayTimetable, overrides: &[SimOverride]) -> usize {
        let mut applied = 0usize;
        for ov in overrides {
            if self
                .inject_disruption(timetable, &ov.trip_id, ov.delay_min, ov.canceled)
                .is_some()
            {
                applied += 1;
            }
        }
        applied
    }

    pub fn inject_disruption(
        &mut self,
        timetable: &DayTimetable,
        trip_internal_id: &str,
        delay_min: i32,
        canceled: bool,
    ) -> Option<u32> {
        let trip_idx = timetable
            .trips
            .iter()
            .find(|t| t.internal_id == trip_internal_id || t.raw_trip_id == trip_internal_id)
            .map(|t| t.idx)?;

        if self.date_str.is_empty() {
            self.date_str = timetable.date_str.clone();
        }
        self.by_trip_idx.insert(
            trip_idx,
            TripLiveStatus {
                delay_min: Some(delay_min.max(0)),
                canceled,
                is_simulated: true,
                source: "simulated".to_string(),
                stop_arr_delays: HashMap::new(),
                stop_dep_delays: HashMap::new(),
                skipped_stops: HashSet::new(),
            },
        );
        if !self.simulated_trip_ids.contains(&trip_internal_id.to_string()) {
            self.simulated_trip_ids.push(trip_internal_id.to_string());
        }
        Some(trip_idx)
    }

    pub fn clear_simulated(&mut self) {
        self.by_trip_idx.retain(|_, v| !v.is_simulated);
        self.simulated_trip_ids.clear();
    }

    /// Look up observed delay for `st_idx`, falling back to sibling sub-hubs sharing the same `hub_id`
    /// when a GTFS-RT `StopTimeUpdate` only reported the parent station's `stop_id` on a split hub.
    #[inline]
    fn lookup_stop_or_hub(
        map: &HashMap<u32, i32>,
        timetable: &DayTimetable,
        st_idx: u32,
    ) -> Option<i32> {
        if let Some(&d) = map.get(&st_idx) {
            return Some(d);
        }
        let hub_id = timetable.stations.get(st_idx as usize)?.hub_id;
        let hub = timetable.hubs.get(hub_id as usize)?;
        if hub.member_stations.len() > 1 {
            for &sib in &hub.member_stations {
                if sib != st_idx {
                    if let Some(&d) = map.get(&sib) {
                        return Some(d);
                    }
                }
            }
        }
        None
    }

    #[inline]
    fn is_stop_or_hub_skipped(
        skipped: &HashSet<u32>,
        timetable: &DayTimetable,
        st_idx: u32,
    ) -> bool {
        if skipped.is_empty() {
            return false;
        }
        if skipped.contains(&st_idx) {
            return true;
        }
        let Some(st) = timetable.stations.get(st_idx as usize) else {
            return false;
        };
        let Some(hub) = timetable.hubs.get(st.hub_id as usize) else {
            return false;
        };
        hub.member_stations.len() > 1
            && hub.member_stations.iter().any(|&sib| sib != st_idx && skipped.contains(&sib))
    }

    #[inline]
    pub fn is_stop_skipped(&self, timetable: &DayTimetable, trip_idx: u32, stop_pos: usize) -> bool {
        let Some(live) = self.by_trip_idx.get(&trip_idx) else {
            return false;
        };
        if live.canceled {
            return true;
        }
        let Some(trip) = timetable.trips.get(trip_idx as usize) else {
            return false;
        };
        let Some(&st_idx) = trip.stop_indices.get(stop_pos) else {
            return false;
        };
        Self::is_stop_or_hub_skipped(&live.skipped_stops, timetable, st_idx)
    }

    /// Resolve observed live arrival delay at `stop_pos` along `trip_idx`.
    /// Returns `Some((raw_delay_min, is_stop_specific))`, preserving explicit `0` (on-time) signals
    /// without smearing upstream spikes over stops that have their own update.
    fn resolve_arr_delay(
        &self,
        timetable: &DayTimetable,
        trip_idx: u32,
        stop_pos: usize,
    ) -> Option<(i32, bool)> {
        let live = self.by_trip_idx.get(&trip_idx)?;
        if live.canceled {
            return None;
        }
        let trip = &timetable.trips[trip_idx as usize];
        let st_idx = trip.stop_indices[stop_pos];
        if Self::is_stop_or_hub_skipped(&live.skipped_stops, timetable, st_idx) {
            return None;
        }

        if let Some(d) = Self::lookup_stop_or_hub(&live.stop_arr_delays, timetable, st_idx) {
            return Some((d, true));
        }
        if stop_pos == 0 {
            if let Some(d) = Self::lookup_stop_or_hub(&live.stop_dep_delays, timetable, st_idx) {
                return Some((d, true));
            }
        }
        // GTFS-RT propagation: nearest preceding stop update carries forward with wider uncertainty
        for p in (0..stop_pos).rev() {
            let p_st = trip.stop_indices[p];
            if let Some(d) = Self::lookup_stop_or_hub(&live.stop_dep_delays, timetable, p_st) {
                return Some((d, false));
            }
            if let Some(d) = Self::lookup_stop_or_hub(&live.stop_arr_delays, timetable, p_st) {
                return Some((d, false));
            }
        }
        live.delay_min.map(|d| (d, live.is_simulated))
    }

    pub fn stop_arr_delay_at(&self, timetable: &DayTimetable, trip_idx: u32, stop_pos: usize) -> Option<i32> {
        self.resolve_arr_delay(timetable, trip_idx, stop_pos)
            .map(|(d, _)| d.max(0))
    }

    /// Stop-specific live arrival delay (or trip-level delay when no per-stop updates exist)
    /// for RTRP contradiction / shift checks without smearing upstream delays onto downstream stops.
    pub fn stop_specific_arr_delay_at(
        &self,
        timetable: &DayTimetable,
        trip_idx: u32,
        stop_pos: usize,
    ) -> Option<i32> {
        let live = self.by_trip_idx.get(&trip_idx)?;
        if let Some((d, is_spec)) = self.resolve_arr_delay(timetable, trip_idx, stop_pos) {
            if is_spec || (live.stop_arr_delays.is_empty() && live.stop_dep_delays.is_empty()) {
                return Some(d.max(0));
            }
        }
        None
    }

    /// Resolve observed live departure delay at `stop_pos` along `trip_idx`.
    /// Returns `Some((raw_delay_min, is_stop_specific))`, preserving explicit `0` (on-time) signals.
    fn resolve_dep_delay(
        &self,
        timetable: &DayTimetable,
        trip_idx: u32,
        stop_pos: usize,
    ) -> Option<(i32, bool)> {
        let live = self.by_trip_idx.get(&trip_idx)?;
        if live.canceled {
            return None;
        }
        let trip = &timetable.trips[trip_idx as usize];
        let st_idx = trip.stop_indices[stop_pos];
        if Self::is_stop_or_hub_skipped(&live.skipped_stops, timetable, st_idx) {
            return None;
        }

        if let Some(d) = Self::lookup_stop_or_hub(&live.stop_dep_delays, timetable, st_idx) {
            return Some((d.max(0), true));
        }
        if let Some(arr_d) = Self::lookup_stop_or_hub(&live.stop_arr_delays, timetable, st_idx) {
            let dwell = (trip.dep_mins[stop_pos] - trip.arr_mins[stop_pos]).max(0);
            let floor = if timetable.is_kopfbahnhof_stop(st_idx) { 5 } else { 2 };
            let recoverable = (dwell - floor).max(0);
            return Some(((arr_d - recoverable).max(0), true));
        }
        for p in (0..stop_pos).rev() {
            let p_st = trip.stop_indices[p];
            if let Some(d) = Self::lookup_stop_or_hub(&live.stop_dep_delays, timetable, p_st) {
                return Some((d.max(0), false));
            }
            if let Some(d) = Self::lookup_stop_or_hub(&live.stop_arr_delays, timetable, p_st) {
                return Some((d.max(0), false));
            }
        }
        live.delay_min.map(|d| (d.max(0), live.is_simulated))
    }

    pub fn stop_dep_delay_at(&self, timetable: &DayTimetable, trip_idx: u32, stop_pos: usize) -> Option<i32> {
        self.resolve_dep_delay(timetable, trip_idx, stop_pos)
            .map(|(d, _)| d.max(0))
    }

    /// Explicit stop-level departure delay reported by GTFS-RT at `stop_pos` (or its hub),
    /// without falling back to arrival-dwell recovery or upstream propagation.
    pub fn explicit_stop_dep_delay_at(
        &self,
        timetable: &DayTimetable,
        trip_idx: u32,
        stop_pos: usize,
    ) -> Option<i32> {
        let live = self.by_trip_idx.get(&trip_idx)?;
        if live.canceled {
            return None;
        }
        let trip = timetable.trips.get(trip_idx as usize)?;
        let &st_idx = trip.stop_indices.get(stop_pos)?;
        if Self::is_stop_or_hub_skipped(&live.skipped_stops, timetable, st_idx) {
            return None;
        }
        Self::lookup_stop_or_hub(&live.stop_dep_delays, timetable, st_idx).map(|d| d.max(0))
    }

    /// Stop-specific live departure delay (or trip-level delay when no per-stop updates exist)
    /// for RTRP contradiction / shift checks.
    pub fn stop_specific_dep_delay_at(
        &self,
        timetable: &DayTimetable,
        trip_idx: u32,
        stop_pos: usize,
    ) -> Option<i32> {
        let live = self.by_trip_idx.get(&trip_idx)?;
        if let Some((d, is_spec)) = self.resolve_dep_delay(timetable, trip_idx, stop_pos) {
            if is_spec || (live.stop_arr_delays.is_empty() && live.stop_dep_delays.is_empty()) {
                return Some(d.max(0));
            }
        }
        None
    }

    /// Most recent passed/active upstream stop `p <= board_leg` along `trip_idx` having an
    /// explicit GTFS-RT stop delay (preferring `stop_arr_delays`, falling back to `stop_dep_delays`).
    /// Uses `trip.arr_mins[p] <= now_min + 2` when feed time for `timetable.date_str` is known,
    /// falling back to max `p <= board_leg` when feed time is unavailable.
    pub fn latest_upstream_delay(
        &self,
        timetable: &DayTimetable,
        trip_idx: u32,
        board_leg: usize,
    ) -> Option<(i32, String)> {
        let live = self.by_trip_idx.get(&trip_idx)?;
        if live.canceled || live.is_simulated {
            return None;
        }
        if live.stop_arr_delays.is_empty() && live.stop_dep_delays.is_empty() {
            return None;
        }
        let trip = timetable.trips.get(trip_idx as usize)?;
        if trip.stop_indices.is_empty() {
            return None;
        }
        let now_min_opt = if let (Some(fdate), Some(m)) =
            (self.feed_local_date.as_deref(), self.feed_local_min)
        {
            if fdate == timetable.date_str {
                Some(m)
            } else {
                return None;
            }
        } else if let Some(ts) = self.feed_timestamp {
            let dt = utc_ts_to_berlin(ts as i64)?;
            if dt.format("%Y-%m-%d").to_string() != timetable.date_str {
                return None;
            }
            Some((dt.hour() * 60 + dt.minute()) as i32)
        } else {
            None
        };
        let max_p = board_leg.min(trip.stop_indices.len() - 1);
        for p in (0..=max_p).rev() {
            if let Some(now_min) = now_min_opt {
                if trip.arr_mins[p] > now_min + 2 {
                    continue;
                }
            }
            let st_idx = trip.stop_indices[p];
            let delay_opt = Self::lookup_stop_or_hub(&live.stop_arr_delays, timetable, st_idx)
                .or_else(|| Self::lookup_stop_or_hub(&live.stop_dep_delays, timetable, st_idx));
            if let Some(d) = delay_opt {
                let name = timetable
                    .stations
                    .get(st_idx as usize)
                    .map(|s| s.name.clone())
                    .unwrap_or_default();
                return Some((d.max(0), name));
            }
        }
        None
    }

    /// Horizon-aware departure delay forecast `(mean_delay_min, sigma_dep_min)` for an outgoing leg.
    pub fn dep_delay_forecast(
        &self,
        timetable: &DayTimetable,
        trip_idx: u32,
        stop_pos: usize,
    ) -> Option<LiveDepForecast> {
        let live = self.by_trip_idx.get(&trip_idx)?;
        if live.canceled {
            return None;
        }
        let (raw_obs, is_stop_specific) = self.resolve_dep_delay(timetable, trip_idx, stop_pos)?;
        let raw_delay_min = raw_obs.max(0);
        if raw_delay_min < 3 {
            let sigma_0 = if is_stop_specific { 1.2 } else { 2.0 };
            return Some(LiveDepForecast {
                raw_delay_min,
                is_stop_specific,
                horizon_min: 30.0,
                mean_delay_min: raw_delay_min as f64,
                sigma_dep_min: sigma_0,
            });
        }
        let trip = &timetable.trips[trip_idx as usize];
        let horizon_min = if live.is_simulated {
            10.0
        } else {
            self.horizon_to_stop_min(timetable, trip.dep_mins[stop_pos] + raw_delay_min)
                .unwrap_or(30.0)
                .clamp(0.0, 240.0)
        };
        let rec_frac = if is_stop_specific {
            (0.04 * (horizon_min / 30.0).min(1.5)).min(0.08)
        } else {
            (0.10 * (horizon_min / 30.0).sqrt()).clamp(0.03, 0.18)
        };
        let mean_delay_min = (raw_delay_min as f64) * (1.0 - rec_frac);
        let sigma_0 = if is_stop_specific { 1.2 } else { 2.0 };
        let sigma_dep_min = (sigma_0
            + 0.45 * horizon_min.sqrt()
            + 0.05 * (raw_delay_min.min(60) as f64) * (horizon_min / (horizon_min + 10.0)).sqrt())
        .clamp(1.2, 14.0);
        Some(LiveDepForecast {
            raw_delay_min,
            is_stop_specific,
            horizon_min,
            mean_delay_min,
            sigma_dep_min,
        })
    }

    #[inline]
    fn horizon_to_stop_min(&self, timetable: &DayTimetable, event_min: i32) -> Option<f64> {
        if let (Some(fdate), Some(now_min)) = (self.feed_local_date.as_deref(), self.feed_local_min) {
            if fdate != timetable.date_str {
                return None;
            }
            return Some((event_min - now_min).max(0) as f64);
        }
        horizon_to_stop_min_from_ts(timetable, self.feed_timestamp, event_min)
    }

    /// Condition a static stop-event DelayDist on live observed status with horizon-aware uncertainty.
    pub fn effective_dist(
        &self,
        model: &DelayModel,
        timetable: &DayTimetable,
        trip_idx: u32,
        stop_pos: usize,
        base: &DelayDist,
    ) -> (DelayDist, Option<i32>, bool) {
        let (dist, obs, can, _) = self.effective_dist_with_sigma(model, timetable, trip_idx, stop_pos, base);
        (dist, obs, can)
    }

    /// Same as `effective_dist`, also returning the continuous Gaussian `sigma` when conditioned on `obs_delay > 0`.
    /// Precedence: `?sim=` manual override > GTFS-RT cancel > `RTRP` ML snapshot > GTFS-RT/static `DelayModel` fallback.
    pub fn effective_dist_with_sigma(
        &self,
        model: &DelayModel,
        timetable: &DayTimetable,
        trip_idx: u32,
        stop_pos: usize,
        base: &DelayDist,
    ) -> (DelayDist, Option<i32>, bool, Option<f64>) {
        let live_opt = self.by_trip_idx.get(&trip_idx);
        let is_sim = live_opt.is_some_and(|l| l.is_simulated);
        if let Some(live) = live_opt {
            if live.canceled || self.is_stop_skipped(timetable, trip_idx, stop_pos) {
                let mut d = base.clone();
                d.p_cancel = 1.0;
                return (d, live.delay_min.map(|x| x.max(0)), true, None);
            }
        }
        let trip = &timetable.trips[trip_idx as usize];
        if !is_sim {
            if let Some(rtrp) = self.fresh_rtrp_snapshot() {
                if let Some(ev) = rtrp.lookup_trip_stop(
                    &trip.internal_id,
                    &trip.raw_trip_id,
                    stop_pos as u16,
                    Some(false),
                ) {
                    let live_arr_spec = self.stop_specific_arr_delay_at(timetable, trip_idx, stop_pos);
                    if !self.rtrp_event_contradicts_for_event(timetable, ev, live_arr_spec, trip.arr_mins[stop_pos]) {
                        let shift_min = rtrp_live_shift_min(ev, live_arr_spec);
                        let obs_delay = live_arr_spec
                            .or_else(|| self.resolve_arr_delay(timetable, trip_idx, stop_pos).map(|(d, _)| d.max(0)))
                            .or_else(|| ev.d_obs().map(|d| d.max(0)));
                        if ev.is_canceled() {
                            let mut d = base.clone();
                            d.p_cancel = 1.0;
                            return (d, obs_delay, true, None);
                        }
                        let dist = ev.project_to_delay_dist_15_shifted(model, shift_min);
                        return (dist, obs_delay, false, None);
                    }
                }
            }
        }
        let Some(live) = live_opt else {
            return (base.clone(), None, false, None);
        };
        let Some((raw_obs, is_stop_specific)) = self.resolve_arr_delay(timetable, trip_idx, stop_pos) else {
            return (base.clone(), None, false, None);
        };
        let obs_delay = raw_obs.max(0);
        let horizon = if live.is_simulated {
            Some(10.0)
        } else {
            self.horizon_to_stop_min(timetable, trip.arr_mins[stop_pos] + obs_delay)
        };

        let h = horizon.unwrap_or(30.0).clamp(0.0, 240.0);
        let base_sigma = if obs_delay == 0 {
            if is_stop_specific { 1.4 } else { 2.2 }
        } else if is_stop_specific {
            1.5
        } else {
            2.5
        };
        let sigma = if obs_delay == 0 {
            (base_sigma + 0.45 * h.sqrt()).clamp(1.4, 8.0)
        } else {
            (base_sigma + 0.50 * h.sqrt() + 0.06 * (obs_delay.min(60) as f64)).clamp(1.5, 14.0)
        };
        let p_can = if obs_delay == 0 { base.p_cancel } else { base.p_cancel.max(0.01) };
        let live_dist = model.residual_around_observed(obs_delay, sigma, p_can);
        let max_w = if is_stop_specific { 0.96 } else { 0.90 };
        let w_live = (max_w * (-h / 240.0).exp()).clamp(0.0, max_w);
        let blended = DelayModel::blend_dists(&live_dist, base, w_live);
        let out_sigma = if obs_delay > 0 { Some(sigma) } else { None };
        (blended, Some(obs_delay), false, out_sigma)
    }

    /// Expected departure delay (minutes) at `stop_pos` along `trip_idx`, consistent with
    /// origin departure forecast / RTRP departure events and Kopfbahnhof-aware dwell recovery.
    pub fn expected_dep_delay_at(
        &self,
        model: &DelayModel,
        timetable: &DayTimetable,
        trip_idx: u32,
        stop_pos: usize,
        expected_arr_delay_min: f64,
    ) -> f64 {
        let Some(trip) = timetable.trips.get(trip_idx as usize) else {
            return expected_arr_delay_min.max(0.0);
        };
        let n = trip.stop_indices.len();
        if n == 0 || stop_pos + 1 >= n {
            return expected_arr_delay_min.max(0.0);
        }
        if stop_pos == 0 {
            let live_opt = self.by_trip_idx.get(&trip_idx);
            if live_opt.is_some_and(|l| l.canceled) || self.is_stop_skipped(timetable, trip_idx, 0) {
                return 0.0;
            }
            let is_sim = live_opt.is_some_and(|l| l.is_simulated);
            if !is_sim {
                if let Some(rtrp) = self.fresh_rtrp_snapshot() {
                    if let Some(ev) = rtrp.lookup_trip_stop(
                        &trip.internal_id,
                        &trip.raw_trip_id,
                        0,
                        Some(true),
                    ) {
                        if (ev.flags & crate::rtrp::FLAG_DEPARTURE) != 0 {
                            let live_dep_spec = self.stop_specific_dep_delay_at(timetable, trip_idx, 0);
                            if !self.rtrp_event_contradicts_for_event(timetable, ev, live_dep_spec, trip.dep_mins[0]) {
                                if ev.is_canceled() {
                                    return 0.0;
                                }
                                let shift_min = rtrp_live_shift_min(ev, live_dep_spec);
                                let dist = ev.project_to_delay_dist_15_shifted(model, shift_min);
                                return model.mean_delay(&dist).max(0.0);
                            }
                        }
                    }
                }
            }
            if let Some(fc) = self.dep_delay_forecast(timetable, trip_idx, 0) {
                return fc.mean_delay_min.max(0.0);
            }
            return self
                .stop_dep_delay_at(timetable, trip_idx, 0)
                .map(|d| d as f64)
                .unwrap_or(0.0)
                .max(0.0);
        }
        let st_idx = trip.stop_indices[stop_pos];
        let dwell = (trip.dep_mins[stop_pos] - trip.arr_mins[stop_pos]).max(0);
        let floor = if timetable.is_kopfbahnhof_stop(st_idx) {
            5.0
        } else {
            2.0
        };
        let recoverable = (dwell as f64 - floor).max(0.0);
        let mut est_dep = (expected_arr_delay_min - recoverable).max(0.0);
        if let Some(explicit_dep) = self.explicit_stop_dep_delay_at(timetable, trip_idx, stop_pos) {
            est_dep = est_dep.max(explicit_dep as f64);
        }
        est_dep
    }

    /// Carry forward same-day already-passed stop observations (and completed trips)
    /// from the prior GTFS-RT `LiveOverlay` when `realtime.gtfs.de` prunes elapsed stops.
    pub fn retain_passed_stops_from(&mut self, prev: &LiveOverlay, timetable: &DayTimetable) {
        if self.date_str.is_empty()
            || self.date_str != prev.date_str
            || prev.by_trip_idx.is_empty()
        {
            return;
        }
        let Some(now_min) = self.feed_local_min else {
            return;
        };

        for (&trip_idx, prev_st) in &prev.by_trip_idx {
            if prev_st.is_simulated {
                continue;
            }
            let Some(trip) = timetable.trips.get(trip_idx as usize) else {
                continue;
            };
            if trip.service_day_offset != 0 {
                continue;
            }

            if let Some(cur) = self.by_trip_idx.get_mut(&trip_idx) {
                if cur.canceled {
                    continue;
                }
                let was_pos_delay = cur.delay_min.unwrap_or(0) > 0
                    || cur.stop_arr_delays.values().any(|&d| d > 0)
                    || cur.stop_dep_delays.values().any(|&d| d > 0);

                // Snapshot fresh observations before mutating `cur`: do not resurrect stale
                // pre-disruption `prev_st` delays at/after any unpassed fresh update or earlier
                // in wall-clock time than any upstream fresh observation on the same trip.
                let mut earliest_unpassed_fresh_pos: Option<usize> = None;
                let mut fresh_times: Vec<(Option<i32>, Option<i32>)> =
                    Vec::with_capacity(trip.stop_indices.len());
                for (pos, &st_idx) in trip.stop_indices.iter().enumerate() {
                    let fa = Self::lookup_stop_or_hub(&cur.stop_arr_delays, timetable, st_idx)
                        .map(|d| trip.arr_mins[pos] + d);
                    let fd = Self::lookup_stop_or_hub(&cur.stop_dep_delays, timetable, st_idx)
                        .map(|d| trip.dep_mins[pos] + d);
                    if earliest_unpassed_fresh_pos.is_none()
                        && (fa.is_some_and(|t| t > now_min + 2)
                            || fd.is_some_and(|t| t > now_min + 2))
                    {
                        earliest_unpassed_fresh_pos = Some(pos);
                    }
                    fresh_times.push((fa, fd));
                }

                let mut max_fresh_upstream_time: Option<i32> = None;
                for (pos, &st_idx) in trip.stop_indices.iter().enumerate() {
                    if earliest_unpassed_fresh_pos.is_some_and(|p0| pos >= p0) {
                        break;
                    }
                    let (fa, fd) = fresh_times[pos];
                    if fa.is_none() {
                        if let Some(d) = Self::lookup_stop_or_hub(&prev_st.stop_arr_delays, timetable, st_idx) {
                            let cand_t = trip.arr_mins[pos] + d;
                            if cand_t <= now_min + 2
                                && max_fresh_upstream_time.is_none_or(|t_up| cand_t >= t_up)
                            {
                                cur.stop_arr_delays.insert(st_idx, d);
                            }
                        }
                    }
                    if let Some(t) = fa {
                        max_fresh_upstream_time =
                            Some(max_fresh_upstream_time.map_or(t, |m| m.max(t)));
                    }
                    if fd.is_none() {
                        if let Some(d) = Self::lookup_stop_or_hub(&prev_st.stop_dep_delays, timetable, st_idx) {
                            let cand_t = trip.dep_mins[pos] + d;
                            if cand_t <= now_min + 2
                                && max_fresh_upstream_time.is_none_or(|t_up| cand_t >= t_up)
                            {
                                cur.stop_dep_delays.insert(st_idx, d);
                            }
                        }
                    }
                    if let Some(t) = fd {
                        max_fresh_upstream_time =
                            Some(max_fresh_upstream_time.map_or(t, |m| m.max(t)));
                    }
                    if !Self::is_stop_or_hub_skipped(&cur.skipped_stops, timetable, st_idx)
                        && Self::is_stop_or_hub_skipped(&prev_st.skipped_stops, timetable, st_idx)
                        && trip.arr_mins[pos] <= now_min + 2
                    {
                        cur.skipped_stops.insert(st_idx);
                    }
                }

                if !was_pos_delay
                    && (cur.delay_min.unwrap_or(0) > 0
                        || cur.stop_arr_delays.values().any(|&d| d > 0)
                        || cur.stop_dep_delays.values().any(|&d| d > 0))
                {
                    self.delayed_trips += 1;
                }
            } else {
                let first_dep = trip.dep_mins.first().copied().unwrap_or(0);
                let last_arr = trip.arr_mins.last().copied().unwrap_or(0);
                let can_retain = if prev_st.canceled {
                    first_dep <= now_min + 5
                } else {
                    last_arr + prev_st.delay_min.unwrap_or(0) <= now_min + 5
                };
                if can_retain {
                    let any_pos_delay = prev_st.delay_min.unwrap_or(0) > 0
                        || prev_st.stop_arr_delays.values().any(|&d| d > 0)
                        || prev_st.stop_dep_delays.values().any(|&d| d > 0);
                    self.matched_trips += 1;
                    if prev_st.canceled {
                        self.canceled_trips += 1;
                    } else if any_pos_delay {
                        self.delayed_trips += 1;
                    }
                    self.by_trip_idx.insert(trip_idx, prev_st.clone());
                }
            }
        }
    }

    pub fn live_track_at(
        &self,
        timetable: &DayTimetable,
        trip_idx: u32,
        stop_pos: usize,
    ) -> Option<&str> {
        let trip = timetable.trips.get(trip_idx as usize)?;
        let &st_idx = trip.stop_indices.get(stop_pos)?;
        self.ob_stop_platforms
            .get(&(trip_idx, st_idx))
            .map(String::as_str)
    }

    pub fn stop_source_at(
        &self,
        timetable: &DayTimetable,
        trip_idx: u32,
        stop_pos: usize,
    ) -> Option<&str> {
        let trip = timetable.trips.get(trip_idx as usize)?;
        let &st_idx = trip.stop_indices.get(stop_pos)?;
        self.ob_stop_sources
            .get(&(trip_idx, st_idx))
            .map(String::as_str)
    }

    pub fn stop_delay_submin_at(
        &self,
        timetable: &DayTimetable,
        trip_idx: u32,
        stop_pos: usize,
    ) -> Option<f64> {
        let trip = timetable.trips.get(trip_idx as usize)?;
        let &st_idx = trip.stop_indices.get(stop_pos)?;
        self.ob_stop_delay_submin.get(&(trip_idx, st_idx)).copied()
    }

    /// Merge a fresh DB OpenBoards overlay into this `LiveOverlay`.
    ///
    /// Hard-caps `max_age_secs` to `OPENBOARDS_MAX_AGE_SECS` (120s) so 6h backfill maps can never
    /// leak into live routing. Tags enriched stops with source strings for clean A/B evaluation.
    pub fn merge_openboards_overlay(
        &mut self,
        timetable: &DayTimetable,
        req: &OpenBoardsOverlayRequest,
        now_ts: i64,
    ) -> OpenBoardsMergeStats {
        let effective_max_age = req.max_age_secs.clamp(1, OPENBOARDS_MAX_AGE_SECS);
        let mut stats = OpenBoardsMergeStats {
            effective_max_age_secs: effective_max_age,
            ..Default::default()
        };
        if req.records.is_empty() {
            return stats;
        }

        // Index stations by normalized station_key/norm_name AND numeric EVA extracted from gtfs_id.
        let mut by_skey: HashMap<&str, Vec<u32>> = HashMap::new();
        let mut by_eva: HashMap<String, Vec<u32>> = HashMap::new();
        for st in &timetable.stations {
            if let Some(sk) = st.station_key.as_deref() {
                if !sk.is_empty() {
                    by_skey.entry(sk).or_default().push(st.idx);
                }
            }
            if !st.norm_name.is_empty() {
                by_skey.entry(st.norm_name.as_str()).or_default().push(st.idx);
            }
            if let Some(ev) = extract_eva_from_gtfs_id(&st.gtfs_id) {
                by_eva.entry(ev).or_default().push(st.idx);
            }
        }

        // Index candidate trip stops by (st_idx, sched_min mod 1440) -> Vec<(trip_idx, stop_pos, is_arr, is_dep)>.
        let mut stop_slot_index: HashMap<(u32, i32), Vec<(u32, usize, bool, bool)>> = HashMap::new();
        let mut needed_st_indices: HashSet<u32> = HashSet::new();
        let mut fresh_recs: Vec<(OpenBoardsOverlayRecord, String, String, Vec<u32>)> = Vec::new();
        for rec in &req.records {
            if rec.updated_ts <= 0 || rec.updated_ts > now_ts + 30 {
                stats.rejected_stale += 1;
                continue;
            }
            if now_ts - rec.updated_ts > effective_max_age {
                stats.rejected_stale += 1;
                continue;
            }
            let eva_n = norm_ob_eva(&rec.eva);
            let cat_n = norm_ob_cat(&rec.cat);
            if cat_n.is_empty() || (eva_n.is_empty() && rec.station_key.as_deref().unwrap_or("").is_empty()) {
                stats.rejected_invalid += 1;
                continue;
            }
            let mut st_matches: Vec<u32> = Vec::new();
            if let Some(sk_raw) = rec.station_key.as_deref() {
                let sk_norm = crate::delay_model::norm_station(sk_raw);
                if let Some(v) = by_skey.get(sk_norm.as_str()) {
                    for &si in v {
                        if !st_matches.contains(&si) {
                            st_matches.push(si);
                        }
                    }
                }
            }
            if let Some(v) = by_eva.get(&eva_n) {
                for &si in v {
                    if !st_matches.contains(&si) {
                        st_matches.push(si);
                    }
                }
            }
            if st_matches.is_empty() {
                stats.accepted_fresh += 1;
                continue;
            }
            for &si in &st_matches {
                needed_st_indices.insert(si);
            }
            stats.accepted_fresh += 1;
            fresh_recs.push((rec.clone(), cat_n, norm_ob_train_num(&rec.train_num), st_matches));
        }

        if fresh_recs.is_empty() || needed_st_indices.is_empty() {
            return stats;
        }

        for trip in &timetable.trips {
            if trip.service_day_offset != 0 {
                continue;
            }
            for (pos, &st_idx) in trip.stop_indices.iter().enumerate() {
                if !needed_st_indices.contains(&st_idx) {
                    continue;
                }
                let am = trip.arr_mins[pos].rem_euclid(1440);
                let dm = trip.dep_mins[pos].rem_euclid(1440);
                if am == dm {
                    stop_slot_index
                        .entry((st_idx, am))
                        .or_default()
                        .push((trip.idx, pos, true, true));
                } else {
                    stop_slot_index
                        .entry((st_idx, am))
                        .or_default()
                        .push((trip.idx, pos, true, false));
                    stop_slot_index
                        .entry((st_idx, dm))
                        .or_default()
                        .push((trip.idx, pos, false, true));
                }
            }
        }

        let source_label = req
            .source
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("openboards:fast");

        for (rec, cat_n, tnum_n, st_matches) in fresh_recs {
            let sm = rec.sched_min.rem_euclid(1440);
            let board_hint = rec.board.as_deref().map(|b| b.trim().to_ascii_lowercase());
            let mut matched_targets: Vec<(u32, usize, u32, bool, bool)> = Vec::new();
            let mut exact_tnum_targets: Vec<(u32, usize, u32, bool, bool)> = Vec::new();
            let mut exact_cat_targets: Vec<(u32, usize, u32, bool, bool)> = Vec::new();

            for &st_idx in &st_matches {
                let Some(cands) = stop_slot_index.get(&(st_idx, sm)) else {
                    continue;
                };
                for &(trip_idx, pos, is_arr, is_dep) in cands {
                    let trip = &timetable.trips[trip_idx as usize];
                    if !ob_cats_compatible(&trip.train_cat, &cat_n) {
                        continue;
                    }
                    let trip_tnum = trip_train_num_norm(trip);
                    let tnum_ok = if !tnum_n.is_empty() {
                        if let Some(ref tt_num) = trip_tnum {
                            tt_num == &tnum_n
                        } else {
                            false
                        }
                    } else {
                        true
                    };
                    if !tnum_ok {
                        continue;
                    }
                    let apply_arr = match board_hint.as_deref() {
                        Some("departures") => is_arr && is_dep,
                        _ => is_arr,
                    };
                    let apply_dep = match board_hint.as_deref() {
                        Some("arrivals") => is_arr && is_dep,
                        _ => is_dep,
                    };
                    let tup = (trip_idx, pos, st_idx, apply_arr, apply_dep);
                    if !tnum_n.is_empty() {
                        exact_tnum_targets.push(tup);
                    }
                    if norm_ob_cat(&trip.train_cat) == cat_n {
                        exact_cat_targets.push(tup);
                    }
                    matched_targets.push(tup);
                }
            }

            // Precedence: exact train_num -> exact cat (unique) -> RE/RB family (unique).
            let chosen: Vec<(u32, usize, u32, bool, bool)> = if !exact_tnum_targets.is_empty() {
                exact_tnum_targets
            } else if exact_cat_targets.len() == 1 {
                exact_cat_targets
            } else if matched_targets.len() == 1 {
                matched_targets
            } else {
                continue;
            };

            let is_real = rec.time_type.trim().eq_ignore_ascii_case("REAL");
            let delay_f = rec
                .delay_min
                .filter(|d| d.is_finite())
                .map(|d| d.clamp(-15.0, 240.0));
            let delay_i = delay_f.map(|d| d.round() as i32);
            let plat_act = rec.platform_actual.trim();
            let has_plat = !plat_act.is_empty();

            for (trip_idx, _pos, st_idx, apply_arr, apply_dep) in chosen {
                if self.by_trip_idx.get(&trip_idx).is_some_and(|s| s.is_simulated) {
                    continue;
                }
                let trip = &timetable.trips[trip_idx as usize];
                let was_missing = !self.by_trip_idx.contains_key(&trip_idx);
                let prev_had_pos_delay = self.by_trip_idx.get(&trip_idx).is_some_and(|s| {
                    s.delay_min.unwrap_or(0) > 0
                        || s.stop_arr_delays.values().any(|&d| d > 0)
                        || s.stop_dep_delays.values().any(|&d| d > 0)
                });
                let prev_canceled = self.by_trip_idx.get(&trip_idx).is_some_and(|s| s.canceled);

                let status = self.by_trip_idx.entry(trip_idx).or_insert_with(|| TripLiveStatus {
                    delay_min: None,
                    canceled: false,
                    is_simulated: false,
                    source: source_label.to_string(),
                    stop_arr_delays: HashMap::new(),
                    stop_dep_delays: HashMap::new(),
                    skipped_stops: HashSet::new(),
                });
                if was_missing {
                    self.matched_trips += 1;
                    stats.filled_missing_trips += 1;
                } else if !status.source.contains("openboards") {
                    status.source = format!("{}+openboards", status.source);
                }

                let mut touched = false;

                // Stop-scoped cancellation (promote to trip-level only if every stop is skipped).
                if rec.is_canceled && status.skipped_stops.insert(st_idx) {
                    stats.added_cancels += 1;
                    touched = true;
                    let all_skipped = trip
                        .stop_indices
                        .iter()
                        .all(|si| status.skipped_stops.contains(si));
                    if all_skipped {
                        status.canceled = true;
                    }
                    self.ob_stop_sources
                        .insert((trip_idx, st_idx), "openboards:cancel".to_string());
                }

                // Delay: sub-minute REAL overrides stale GTFS-RT; non-REAL only backfills missing.
                if let (Some(df), Some(di)) = (delay_f, delay_i) {
                    let mut wrote_delay = false;
                    if apply_arr && (is_real || !status.stop_arr_delays.contains_key(&st_idx)) {
                        status.stop_arr_delays.insert(st_idx, di);
                        wrote_delay = true;
                    }
                    if apply_dep && (is_real || !status.stop_dep_delays.contains_key(&st_idx)) {
                        status.stop_dep_delays.insert(st_idx, di);
                        wrote_delay = true;
                    }
                    if wrote_delay {
                        stats.updated_delays += 1;
                        touched = true;
                        if is_real {
                            self.ob_stop_delay_submin.insert((trip_idx, st_idx), df);
                            self.ob_stop_sources
                                .entry((trip_idx, st_idx))
                                .and_modify(|src| {
                                    if src != "openboards:cancel" {
                                        *src = "openboards:real".to_string();
                                    }
                                })
                                .or_insert_with(|| "openboards:real".to_string());
                        } else {
                            self.ob_stop_sources
                                .entry((trip_idx, st_idx))
                                .or_insert_with(|| "openboards:est".to_string());
                        }
                        if status.delay_min.is_none() {
                            status.delay_min = Some(di);
                        }
                    }
                }

                // Live platform change (pp -> pa), live track info, or revert back to planned platform.
                if has_plat
                    && self
                        .ob_stop_platforms
                        .get(&(trip_idx, st_idx))
                        .map(String::as_str)
                        != Some(plat_act)
                {
                    self.ob_stop_platforms
                        .insert((trip_idx, st_idx), plat_act.to_string());
                    stats.updated_platforms += 1;
                    touched = true;
                    self.ob_stop_sources
                        .entry((trip_idx, st_idx))
                        .or_insert_with(|| "openboards:plat".to_string());
                }

                if touched {
                    stats.matched_stops += 1;
                }

                let now_canceled = status.canceled;
                let now_has_pos_delay = status.delay_min.unwrap_or(0) > 0
                    || status.stop_arr_delays.values().any(|&d| d > 0)
                    || status.stop_dep_delays.values().any(|&d| d > 0);
                if was_missing {
                    if now_canceled {
                        self.canceled_trips += 1;
                    } else if now_has_pos_delay {
                        self.delayed_trips += 1;
                    }
                } else {
                    if !prev_canceled && now_canceled {
                        self.canceled_trips += 1;
                        if prev_had_pos_delay {
                            self.delayed_trips = self.delayed_trips.saturating_sub(1);
                        }
                    } else if !prev_canceled && !prev_had_pos_delay && now_has_pos_delay {
                        self.delayed_trips += 1;
                    } else if !prev_canceled && prev_had_pos_delay && !now_has_pos_delay {
                        self.delayed_trips = self.delayed_trips.saturating_sub(1);
                    }
                }
            }
        }

        if stats.matched_stops > 0 {
            self.openboards_overlay_ts = Some(req.captured_ts.min(now_ts));
            self.openboards_matched_stops = self.ob_stop_sources.len();
            self.openboards_source = Some(source_label.to_string());
        }
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delay_model::{norm_station, NUM_BINS};
    use crate::gtfs::{Station, Trip};
    use crate::rtrp::{
        quantize_pmf_q16, RtrpEventRecord, FLAG_ARRIVAL, FLAG_HAS_D_OBS, RTRP_NUM_BINS, RTRP_RANK_R,
    };

    #[test]
    fn test_live_overlay_rtrp_gtfs_rt_and_sim_precedence() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        let make_station = |idx: u32, id: &str| Station {
            idx,
            gtfs_id: id.to_string(),
            name: id.to_string(),
            raw_name: id.to_string(),
            norm_name: norm_station(id),
            station_key: None,
            hub_id: idx,
            hub_name: id.to_string(),
            zone_label: None,
            lat: 50.0,
            lon: 8.0,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 2,
            rho: 0.1,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let mut pmf_zero_15 = [0.0f32; NUM_BINS];
        pmf_zero_15[0] = 1.0;
        let base = DelayDist { pmf: pmf_zero_15, p_cancel: 0.0 };

        let mut gtfs_id_to_station = HashMap::new();
        gtfs_id_to_station.insert("S0".into(), 0);
        gtfs_id_to_station.insert("S1".into(), 1);
        let trip = Trip {
            idx: 0,
            internal_id: "fv:ICE99".into(),
            raw_trip_id: "ICE99".into(),
            feed: "fv",
            route_short: "ICE 99".into(),
            train_cat: "ICE".into(),
            line_clean: "ICE99".into(),
            is_long_distance: true,
            service_day_offset: 0,
            stop_indices: vec![0, 1],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: vec!["S0".into(), "S1".into()],
            arr_mins: vec![600, 660],
            dep_mins: vec![600, 660],
            next_corridor_dep_gap_mins: vec![u16::MAX, u16::MAX],
            dists: vec![base.clone(), base.clone()],
        };
        let tt = DayTimetable {
            date_str: "2026-12-14".into(),
            is_weekend: false,
            stations: vec![make_station(0, "S0"), make_station(1, "S1")],
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 2],
            gtfs_id_to_station,
            trips: vec![trip],
            raw_trip_to_indices: HashMap::new(),
            connections: Vec::new(),
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };

        // RTRP predicts +18m (bin 9) with p_cancel = 0.08, d_obs = 12
        let mut pmf20 = [0.0f64; RTRP_NUM_BINS];
        pmf20[9] = 1.0;
        let ev = RtrpEventRecord {
            stop_seq: 1,
            flags: FLAG_ARRIVAL | FLAG_HAS_D_OBS,
            p_cancel: 0.08,
            pmf_q16: quantize_pmf_q16(&pmf20),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 12,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let bytes = RtrpSnapshot::encode(100, 200, &[("fv:ICE99", &[ev])]).unwrap();
        let snap = RtrpSnapshot::from_bytes(&bytes).unwrap();

        // 1. Without RTRP -> static base
        let overlay_none = LiveOverlay::default();
        let (d0, obs0, can0) = overlay_none.effective_dist(&model, &tt, 0, 1, &base);
        assert_eq!(d0.pmf[0], 1.0);
        assert_eq!(obs0, None);
        assert!(!can0);

        // 2. With RTRP -> projected 15-bin PMF centered near 18m + p_cancel 0.08 + d_obs 12
        let mut overlay_rtrp = LiveOverlay {
            rtrp: Some(Arc::new(Some(snap))),
            ..Default::default()
        };
        let (d_rtrp, obs_rtrp, can_rtrp) = overlay_rtrp.effective_dist(&model, &tt, 0, 1, &base);
        assert!((model.mean_delay(&d_rtrp) - 18.0).abs() < 2.5);
        assert!((d_rtrp.p_cancel - 0.08).abs() < 1e-5);
        assert_eq!(obs_rtrp, Some(12));
        assert!(!can_rtrp);

        // 3. `?sim=` overrides RTRP (40m delay)
        overlay_rtrp.inject_disruption(&tt, "fv:ICE99", 40, false);
        let (d_sim, obs_sim, can_sim) = overlay_rtrp.effective_dist(&model, &tt, 0, 1, &base);
        assert!(model.mean_delay(&d_sim) > 35.0);
        assert_eq!(obs_sim, Some(40));
        assert!(!can_sim);

        // 4. `?sim=cancel` overrides RTRP (p_cancel=1.0, canceled=true)
        overlay_rtrp.inject_disruption(&tt, "fv:ICE99", 0, true);
        let (d_can, _, can_flag) = overlay_rtrp.effective_dist(&model, &tt, 0, 1, &base);
        assert_eq!(d_can.p_cancel, 1.0);
        assert!(can_flag);

        // 5. Clearing simulated restores RTRP cleanly
        overlay_rtrp.clear_simulated();
        let (d_restored, obs_restored, can_restored) = overlay_rtrp.effective_dist(&model, &tt, 0, 1, &base);
        assert!((model.mean_delay(&d_restored) - 18.0).abs() < 2.5);
        assert_eq!(obs_restored, Some(12));
        assert!(!can_restored);

        // 6. Date-gating prevents cross-date RTRP leakage
        let bytes_dated = RtrpSnapshot::encode(1_797_341_234, 1_797_355_634, &[]).unwrap();
        let snap_dated = RtrpSnapshot::from_bytes(&bytes_dated).unwrap();
        assert!(rtrp_applies_to_date(&snap_dated, "2026-12-15"));
        assert!(!rtrp_applies_to_date(&snap_dated, "2026-12-19"));
    }

    #[test]
    fn test_rtrp_staleness_and_live_contradiction_guards() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        let make_station = |idx: u32, id: &str| Station {
            idx,
            gtfs_id: id.to_string(),
            name: id.to_string(),
            raw_name: id.to_string(),
            norm_name: norm_station(id),
            station_key: None,
            hub_id: idx,
            hub_name: id.to_string(),
            zone_label: None,
            lat: 50.0,
            lon: 8.0,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 2,
            rho: 0.1,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let mut pmf_zero_15 = [0.0f32; NUM_BINS];
        pmf_zero_15[0] = 1.0;
        let base = DelayDist { pmf: pmf_zero_15, p_cancel: 0.0 };

        let mut gtfs_id_to_station = HashMap::new();
        gtfs_id_to_station.insert("S0".into(), 0);
        gtfs_id_to_station.insert("S1".into(), 1);
        let trip = Trip {
            idx: 0,
            internal_id: "fv:ICE99".into(),
            raw_trip_id: "ICE99".into(),
            feed: "fv",
            route_short: "ICE 99".into(),
            train_cat: "ICE".into(),
            line_clean: "ICE99".into(),
            is_long_distance: true,
            service_day_offset: 0,
            stop_indices: vec![0, 1],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: vec!["S0".into(), "S1".into()],
            arr_mins: vec![600, 660],
            dep_mins: vec![600, 660],
            next_corridor_dep_gap_mins: vec![u16::MAX, u16::MAX],
            dists: vec![base.clone(), base.clone()],
        };
        let tt = DayTimetable {
            date_str: "2026-12-15".into(),
            is_weekend: false,
            stations: vec![make_station(0, "S0"), make_station(1, "S1")],
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 2],
            gtfs_id_to_station,
            trips: vec![trip],
            raw_trip_to_indices: HashMap::new(),
            connections: Vec::new(),
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };

        // 1. Stale RTRP snapshot (age > 900s vs feed_timestamp) is rejected and falls back to GTFS-RT (+10m)
        let mut pmf_ontime_20 = [0.0f64; RTRP_NUM_BINS];
        pmf_ontime_20[0] = 1.0;
        let ev_ontime = RtrpEventRecord {
            stop_seq: 1,
            flags: FLAG_ARRIVAL | FLAG_HAS_D_OBS,
            p_cancel: 0.0,
            pmf_q16: quantize_pmf_q16(&pmf_ontime_20),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 0,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let feed_ts = 1_797_342_000i64;
        let stale_ts = feed_ts - (RTRP_MAX_AGE_SECS + 60);
        let stale_bytes = RtrpSnapshot::encode(stale_ts, stale_ts + 7200, &[("fv:ICE99", &[ev_ontime.clone()])]).unwrap();
        let stale_snap = Arc::new(Some(RtrpSnapshot::from_bytes(&stale_bytes).unwrap()));

        let mut stop_arr_delays = HashMap::new();
        stop_arr_delays.insert(1u32, 10);
        let mut ov_stale = LiveOverlay {
            date_str: "2026-12-15".into(),
            feed_timestamp: Some(feed_ts as u64),
            rtrp: Some(stale_snap),
            ..Default::default()
        };
        ov_stale.by_trip_idx.insert(
            0,
            TripLiveStatus {
                delay_min: Some(10),
                canceled: false,
                is_simulated: false,
                source: "live".into(),
                stop_arr_delays,
                stop_dep_delays: HashMap::new(),
                skipped_stops: HashSet::new(),
            },
        );
        assert!(ov_stale.fresh_rtrp_snapshot().is_none());
        let (d_stale_fb, obs_stale_fb, _) = ov_stale.effective_dist(&model, &tt, 0, 1, &base);
        assert_eq!(obs_stale_fb, Some(10));
        assert!(model.mean_delay(&d_stale_fb) >= 8.0);

        // Also test wall-clock staleness when feed_timestamp is None and snapshot_ts >= 1_700_000_000
        let wall_stale_ts = Utc::now().timestamp() - (RTRP_MAX_AGE_SECS + 120);
        let wall_stale_bytes =
            RtrpSnapshot::encode(wall_stale_ts, wall_stale_ts + 7200, &[("fv:ICE99", &[ev_ontime])]).unwrap();
        let ov_wall_stale = LiveOverlay {
            feed_timestamp: None,
            rtrp: Some(Arc::new(Some(RtrpSnapshot::from_bytes(&wall_stale_bytes).unwrap()))),
            ..Default::default()
        };
        assert!(ov_wall_stale.fresh_rtrp_snapshot().is_none());

        // 2. Fresh snapshot whose RTRP event contradicts live GTFS-RT is rejected in favor of live GTFS-RT:
        //    (a) RTRP d_obs=12m (+18m PMF) vs live 0m
        let mut pmf_late_20 = [0.0f64; RTRP_NUM_BINS];
        pmf_late_20[9] = 1.0; // 18m
        let ev_late_12 = RtrpEventRecord {
            stop_seq: 1,
            flags: FLAG_ARRIVAL | FLAG_HAS_D_OBS,
            p_cancel: 0.05,
            pmf_q16: quantize_pmf_q16(&pmf_late_20),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 12,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let fresh_bytes_late = RtrpSnapshot::encode(feed_ts, feed_ts + 7200, &[("fv:ICE99", &[ev_late_12])]).unwrap();
        let mut ov_contra_a = LiveOverlay {
            date_str: "2026-12-15".into(),
            feed_timestamp: Some(feed_ts as u64),
            rtrp: Some(Arc::new(Some(RtrpSnapshot::from_bytes(&fresh_bytes_late).unwrap()))),
            ..Default::default()
        };
        let mut arr_zero = HashMap::new();
        arr_zero.insert(1u32, 0);
        ov_contra_a.by_trip_idx.insert(
            0,
            TripLiveStatus {
                delay_min: Some(0),
                canceled: false,
                is_simulated: false,
                source: "live".into(),
                stop_arr_delays: arr_zero,
                stop_dep_delays: HashMap::new(),
                skipped_stops: HashSet::new(),
            },
        );
        assert!(ov_contra_a.fresh_rtrp_snapshot().is_some());
        let (d_ca, obs_ca, _) = ov_contra_a.effective_dist(&model, &tt, 0, 1, &base);
        assert_eq!(obs_ca, Some(0));
        assert!(model.mean_delay(&d_ca) < 3.0, "expected GTFS-RT 0m fallback, got {}", model.mean_delay(&d_ca));

        //    (b) RTRP 0m (no d_obs) vs live +12m
        let ev_ontime_nodobs = RtrpEventRecord {
            stop_seq: 1,
            flags: FLAG_ARRIVAL,
            p_cancel: 0.0,
            pmf_q16: quantize_pmf_q16(&pmf_ontime_20),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: crate::rtrp::RTRP_D_OBS_MISSING,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let fresh_bytes_ot = RtrpSnapshot::encode(feed_ts, feed_ts + 7200, &[("fv:ICE99", &[ev_ontime_nodobs])]).unwrap();
        let mut ov_contra_b = LiveOverlay {
            date_str: "2026-12-15".into(),
            feed_timestamp: Some(feed_ts as u64),
            rtrp: Some(Arc::new(Some(RtrpSnapshot::from_bytes(&fresh_bytes_ot).unwrap()))),
            ..Default::default()
        };
        let mut arr_12 = HashMap::new();
        arr_12.insert(1u32, 12);
        ov_contra_b.by_trip_idx.insert(
            0,
            TripLiveStatus {
                delay_min: Some(12),
                canceled: false,
                is_simulated: false,
                source: "live".into(),
                stop_arr_delays: arr_12,
                stop_dep_delays: HashMap::new(),
                skipped_stops: HashSet::new(),
            },
        );
        let (d_cb, obs_cb, _) = ov_contra_b.effective_dist(&model, &tt, 0, 1, &base);
        assert_eq!(obs_cb, Some(12));
        assert!(model.mean_delay(&d_cb) >= 10.0, "expected GTFS-RT +12m fallback, got {}", model.mean_delay(&d_cb));
    }

    #[test]
    fn test_obs_zero_vs_four_monotonic_and_smooth_across_90m() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        let make_station = |idx: u32, id: &str| Station {
            idx,
            gtfs_id: id.to_string(),
            name: id.to_string(),
            raw_name: id.to_string(),
            norm_name: norm_station(id),
            station_key: None,
            hub_id: idx,
            hub_name: id.to_string(),
            zone_label: None,
            lat: 50.0,
            lon: 8.0,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 2,
            rho: 0.1,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        // Chronic delayed prior (mean ~20m) that previously caused an inversion jump at h >= 90m
        let base_chronic = model.residual_around_observed(20, 4.0, 0.02);
        let now_min = 600i32;

        let make_ov = |arr_m: i32, obs_d: i32| {
            let mut gtfs_id_to_station = HashMap::new();
            gtfs_id_to_station.insert("S0".into(), 0);
            gtfs_id_to_station.insert("S1".into(), 1);
            let trip = Trip {
                idx: 0,
                internal_id: "fv:ICE1".into(),
                raw_trip_id: "ICE1".into(),
                feed: "fv".into(),
                route_short: "ICE 1".into(),
                train_cat: "ICE".into(),
                line_clean: "ICE1".into(),
                is_long_distance: true,
                service_day_offset: 0,
                stop_indices: vec![0, 1],
                stop_coords: vec![(50.0, 8.0), (50.0, 8.0)],
                stop_child_ids: vec!["S0".into(), "S1".into()],
                arr_mins: vec![now_min, arr_m],
                dep_mins: vec![now_min, arr_m],
                next_corridor_dep_gap_mins: vec![u16::MAX, u16::MAX],
                dists: vec![base_chronic.clone(), base_chronic.clone()],
            };
            let tt = DayTimetable {
                date_str: "2026-12-15".into(),
                is_weekend: false,
                stations: vec![make_station(0, "S0"), make_station(1, "S1")],
                hubs: Vec::new(),
                footpaths: vec![Vec::new(); 2],
                gtfs_id_to_station,
                trips: vec![trip],
                raw_trip_to_indices: HashMap::new(),
                connections: Vec::new(),
                static_fwd_all: Vec::new(),
                static_bwd_all: Vec::new(),
                static_fwd_reg: Vec::new(),
                static_bwd_reg: Vec::new(),
                systemanschluss_cfg: Default::default(),
                hub_platforms_cfg: Default::default(),
                kopfbahnhof_keys: Default::default(),
            };
            let mut arr_map = HashMap::new();
            arr_map.insert(1u32, obs_d);
            let mut ov = LiveOverlay {
                date_str: "2026-12-15".into(),
                feed_local_date: Some("2026-12-15".into()),
                feed_local_min: Some(now_min),
                ..Default::default()
            };
            ov.by_trip_idx.insert(
                0,
                TripLiveStatus {
                    delay_min: Some(obs_d),
                    canceled: false,
                    is_simulated: false,
                    source: "live".into(),
                    stop_arr_delays: arr_map,
                    stop_dep_delays: HashMap::new(),
                    skipped_stops: HashSet::new(),
                },
            );
            (tt, ov)
        };

        // 1. At h = 200m, mean(obs=0) <= mean(obs=4)
        let (tt_0, ov_0) = make_ov(now_min + 200, 0);
        let (tt_4, ov_4) = make_ov(now_min + 200, 4);
        let (d0, _, _) = ov_0.effective_dist(&model, &tt_0, 0, 1, &base_chronic);
        let (d4, _, _) = ov_4.effective_dist(&model, &tt_4, 0, 1, &base_chronic);
        let m0 = model.mean_delay(&d0);
        let m4 = model.mean_delay(&d4);
        assert!(m0 <= m4, "expected mean(obs=0)={m0:.3} <= mean(obs=4)={m4:.3} at h=200m");

        // 2. Smooth continuity across h = 90m (no discontinuous jump between h=89 and h=91)
        let (tt_89, ov_89) = make_ov(now_min + 89, 0);
        let (tt_91, ov_91) = make_ov(now_min + 91, 0);
        let (d89, _, _) = ov_89.effective_dist(&model, &tt_89, 0, 1, &base_chronic);
        let (d91, _, _) = ov_91.effective_dist(&model, &tt_91, 0, 1, &base_chronic);
        let m89 = model.mean_delay(&d89);
        let m91 = model.mean_delay(&d91);
        assert!(
            (m91 - m89).abs() < 0.6,
            "expected smooth continuity across h=90m (h=89 -> {m89:.3}, h=91 -> {m91:.3})"
        );
    }

    #[test]
    fn test_rtrp_live_drift_shifts_and_ignores_upstream_propagation() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        let make_station = |idx: u32, id: &str| Station {
            idx,
            gtfs_id: id.to_string(),
            name: id.to_string(),
            raw_name: id.to_string(),
            norm_name: norm_station(id),
            station_key: None,
            hub_id: idx,
            hub_name: id.to_string(),
            zone_label: None,
            lat: 50.0,
            lon: 8.0,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 2,
            rho: 0.1,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let mut pmf_zero_15 = [0.0f32; NUM_BINS];
        pmf_zero_15[0] = 1.0;
        let base = DelayDist { pmf: pmf_zero_15, p_cancel: 0.0 };

        let mut gtfs_id_to_station = HashMap::new();
        gtfs_id_to_station.insert("S0".into(), 0);
        gtfs_id_to_station.insert("S1".into(), 1);
        let trip = Trip {
            idx: 0,
            internal_id: "fv:ICE99".into(),
            raw_trip_id: "ICE99".into(),
            feed: "fv".into(),
            route_short: "ICE 99".into(),
            train_cat: "ICE".into(),
            line_clean: "ICE99".into(),
            is_long_distance: true,
            service_day_offset: 0,
            stop_indices: vec![0, 1],
            stop_coords: vec![(50.0, 8.0), (50.0, 8.0)],
            stop_child_ids: vec!["S0".into(), "S1".into()],
            arr_mins: vec![600, 660],
            dep_mins: vec![600, 660],
            next_corridor_dep_gap_mins: vec![u16::MAX, u16::MAX],
            dists: vec![base.clone(), base.clone()],
        };
        let tt = DayTimetable {
            date_str: "2026-12-15".into(),
            is_weekend: false,
            stations: vec![make_station(0, "S0"), make_station(1, "S1")],
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 2],
            gtfs_id_to_station,
            trips: vec![trip],
            raw_trip_to_indices: HashMap::new(),
            connections: Vec::new(),
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };

        // RTRP snapshot had d_obs = 10m and predicted +18m (bin 9)
        let mut pmf_18 = [0.0f64; RTRP_NUM_BINS];
        pmf_18[9] = 1.0;
        let ev = RtrpEventRecord {
            stop_seq: 1,
            flags: FLAG_ARRIVAL | FLAG_HAS_D_OBS,
            p_cancel: 0.04,
            pmf_q16: quantize_pmf_q16(&pmf_18),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 10,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let feed_ts = 1_797_342_000i64;
        let bytes = RtrpSnapshot::encode(feed_ts, feed_ts + 7200, &[("fv:ICE99", &[ev])]).unwrap();
        let snap = Arc::new(Some(RtrpSnapshot::from_bytes(&bytes).unwrap()));

        // (1) Modest live drift at stop 1 (d_snap=10 -> d_live=16, +6m drift) shifts ML prediction to ~24m (instead of falling back to base/16m)
        let mut arr_16 = HashMap::new();
        arr_16.insert(1u32, 16);
        let mut ov_drift = LiveOverlay {
            date_str: "2026-12-15".into(),
            feed_timestamp: Some(feed_ts as u64),
            rtrp: Some(Arc::clone(&snap)),
            ..Default::default()
        };
        ov_drift.by_trip_idx.insert(
            0,
            TripLiveStatus {
                delay_min: Some(16),
                canceled: false,
                is_simulated: false,
                source: "live".into(),
                stop_arr_delays: arr_16,
                stop_dep_delays: HashMap::new(),
                skipped_stops: HashSet::new(),
            },
        );
        let (d_shift, obs_shift, _) = ov_drift.effective_dist(&model, &tt, 0, 1, &base);
        assert_eq!(obs_shift, Some(16));
        let mean_shift = model.mean_delay(&d_shift);
        assert!(
            (mean_shift - 24.0).abs() < 4.0 && (d_shift.p_cancel - 0.04).abs() < 1e-5,
            "expected RTRP +6m drift shift (~24m, p_cancel=0.04), got mean={mean_shift:.2}, p_cancel={}",
            d_shift.p_cancel
        );

        // (2) Coarse upstream propagation at stop 0 (+2m) without stop-1 update must NOT drop or shift stop-1 RTRP (~18m)
        let mut dep_0 = HashMap::new();
        dep_0.insert(0u32, 2);
        let mut ov_up = LiveOverlay {
            date_str: "2026-12-15".into(),
            feed_timestamp: Some(feed_ts as u64),
            rtrp: Some(snap),
            ..Default::default()
        };
        ov_up.by_trip_idx.insert(
            0,
            TripLiveStatus {
                delay_min: None,
                canceled: false,
                is_simulated: false,
                source: "live".into(),
                stop_arr_delays: HashMap::new(),
                stop_dep_delays: dep_0,
                skipped_stops: HashSet::new(),
            },
        );
        let (d_up, _, _) = ov_up.effective_dist(&model, &tt, 0, 1, &base);
        let mean_up = model.mean_delay(&d_up);
        assert!(
            (mean_up - 18.0).abs() < 2.5,
            "expected upstream propagation not to alter stop-1 RTRP (~18m), got {mean_up:.2}"
        );
    }

    #[test]
    fn test_expected_dep_delay_at_origin_dwell_kopfbahnhof_hold_and_terminus() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");

        let make_station = |idx: u32, id: &str, key: Option<&str>| Station {
            idx,
            gtfs_id: id.to_string(),
            name: id.to_string(),
            raw_name: id.to_string(),
            norm_name: norm_station(id),
            station_key: key.map(str::to_string),
            hub_id: idx,
            hub_name: id.to_string(),
            zone_label: None,
            lat: 50.0,
            lon: 8.0,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 2,
            rho: 0.1,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let base = DelayDist { pmf: pmf_zero, p_cancel: 0.0 };

        let mut gtfs_id_to_station = HashMap::new();
        for (i, id) in ["S0", "S1", "S2", "S3", "S4"].iter().enumerate() {
            gtfs_id_to_station.insert((*id).to_string(), i as u32);
        }
        // S0: origin (dep 600), S1: regular 10m dwell (arr 630, dep 640),
        // S2: Kopfbahnhof 10m dwell (arr 670, dep 680), S3: regular 10m dwell with explicit hold (arr 710, dep 720),
        // S4: terminus (arr 750, dep 750)
        let trip = Trip {
            idx: 0,
            internal_id: "fv:ICE10".into(),
            raw_trip_id: "ICE10".into(),
            feed: "fv".into(),
            route_short: "ICE 10".into(),
            train_cat: "ICE".into(),
            line_clean: "ICE10".into(),
            is_long_distance: true,
            service_day_offset: 0,
            stop_indices: vec![0, 1, 2, 3, 4],
            stop_coords: vec![(50.0, 8.0); 5],
            stop_child_ids: vec!["S0".into(), "S1".into(), "S2".into(), "S3".into(), "S4".into()],
            arr_mins: vec![600, 630, 670, 710, 750],
            dep_mins: vec![600, 640, 680, 720, 750],
            next_corridor_dep_gap_mins: vec![u16::MAX; 5],
            dists: vec![base.clone(); 5],
        };
        let mut kopf = HashSet::new();
        kopf.insert("frankfurt main hbf".to_string());
        let tt = DayTimetable {
            date_str: "2026-12-15".into(),
            is_weekend: false,
            stations: vec![
                make_station(0, "S0", Some("mannheim hbf")),
                make_station(1, "S1", Some("stuttgart hbf")), // not in local `kopf` -> regular floor=2
                make_station(2, "S2", Some("frankfurt main hbf")), // kopfbahnhof floor=5
                make_station(3, "S3", Some("kassel wilhelmshoehe")),
                make_station(4, "S4", Some("berlin hbf")),
            ],
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 5],
            gtfs_id_to_station,
            trips: vec![trip],
            raw_trip_to_indices: HashMap::new(),
            connections: Vec::new(),
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: kopf,
        };

        // Without live data, origin dep = 0.0
        let empty_ov = LiveOverlay::default();
        assert_eq!(empty_ov.expected_dep_delay_at(&model, &tt, 0, 0, 2.5), 0.0);

        let mut stop_dep_delays = HashMap::new();
        stop_dep_delays.insert(0u32, 10); // origin +10m
        stop_dep_delays.insert(3u32, 16); // explicit DB hold +16m at S3
        let mut stop_arr_delays = HashMap::new();
        stop_arr_delays.insert(1u32, 14);
        stop_arr_delays.insert(2u32, 14);
        stop_arr_delays.insert(3u32, 12);
        let mut ov = LiveOverlay {
            date_str: "2026-12-15".into(),
            feed_local_date: Some("2026-12-15".into()),
            feed_local_min: Some(600),
            ..Default::default()
        };
        ov.by_trip_idx.insert(
            0,
            TripLiveStatus {
                delay_min: Some(10),
                canceled: false,
                is_simulated: false,
                source: "live".into(),
                stop_arr_delays,
                stop_dep_delays,
                skipped_stops: HashSet::new(),
            },
        );

        // Origin uses dep_delay_forecast (10m with horizon ~10m -> ~9.87m)
        let origin_dep = ov.expected_dep_delay_at(&model, &tt, 0, 0, 10.0);
        assert!(origin_dep > 9.0 && origin_dep <= 10.0, "origin_dep={origin_dep}");

        // Regular intermediate stop S1: dwell=10, floor=2 -> recoverable=8 -> 14.0 - 8.0 = 6.0
        let reg_dep = ov.expected_dep_delay_at(&model, &tt, 0, 1, 14.0);
        assert!((reg_dep - 6.0).abs() < 1e-6, "reg_dep={reg_dep}");

        // Kopfbahnhof intermediate stop S2: dwell=10, floor=5 -> recoverable=5 -> 14.0 - 5.0 = 9.0
        let kopf_dep = ov.expected_dep_delay_at(&model, &tt, 0, 2, 14.0);
        assert!((kopf_dep - 9.0).abs() < 1e-6, "kopf_dep={kopf_dep}");

        // Explicit DB hold at S3 (16m) overrides dwell-recovered delay (12 - 8 = 4m)
        let hold_dep = ov.expected_dep_delay_at(&model, &tt, 0, 3, 12.0);
        assert!((hold_dep - 16.0).abs() < 1e-6, "hold_dep={hold_dep}");

        // Terminus S4 returns expected_arr_delay_min unchanged
        let term_dep = ov.expected_dep_delay_at(&model, &tt, 0, 4, 11.3);
        assert!((term_dep - 11.3).abs() < 1e-6, "term_dep={term_dep}");

        // Fresh non-simulated RTRP FLAG_DEPARTURE event at origin takes precedence when non-contradicting
        let mut rtrp_pmf = [0.0f64; RTRP_NUM_BINS];
        rtrp_pmf[9] = 1.0; // bin 9 -> ~18 min
        let rtrp_ev = RtrpEventRecord {
            stop_seq: 0,
            flags: crate::rtrp::FLAG_DEPARTURE | FLAG_HAS_D_OBS,
            p_cancel: 0.0,
            pmf_q16: quantize_pmf_q16(&rtrp_pmf),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 14,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let rtrp_bytes = RtrpSnapshot::encode(100, 200, &[("fv:ICE10", &[rtrp_ev])]).unwrap();
        let rtrp_snap = RtrpSnapshot::from_bytes(&rtrp_bytes).unwrap();
        let mut rtrp_ov = LiveOverlay {
            date_str: "2026-12-15".into(),
            feed_local_date: Some("2026-12-15".into()),
            feed_local_min: Some(600),
            rtrp: Some(Arc::new(Some(rtrp_snap))),
            ..Default::default()
        };
        let rtrp_origin_dep = rtrp_ov.expected_dep_delay_at(&model, &tt, 0, 0, 0.0);
        assert!(rtrp_origin_dep > 10.0, "expected RTRP origin dep > 10m, got {rtrp_origin_dep}");

        // Canceled trip at origin returns 0.0 even when RTRP is present
        rtrp_ov.by_trip_idx.insert(
            0,
            TripLiveStatus {
                delay_min: None,
                canceled: true,
                is_simulated: false,
                source: "live".into(),
                stop_arr_delays: HashMap::new(),
                stop_dep_delays: HashMap::new(),
                skipped_stops: HashSet::new(),
            },
        );
        assert_eq!(rtrp_ov.expected_dep_delay_at(&model, &tt, 0, 0, 0.0), 0.0);
    }

    #[test]
    fn test_retain_passed_stops_from_preserves_elapsed_and_drops_future() {
        let make_station = |idx: u32, id: &str, name: &str| Station {
            idx,
            gtfs_id: id.to_string(),
            name: name.to_string(),
            raw_name: name.to_string(),
            norm_name: norm_station(name),
            station_key: Some(norm_station(name)),
            hub_id: idx,
            hub_name: name.to_string(),
            zone_label: None,
            lat: 49.2,
            lon: 8.3,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 2,
            rho: 0.1,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let mut pmf_zero = [0.0f32; NUM_BINS];
        pmf_zero[0] = 1.0;
        let base = DelayDist {
            pmf: pmf_zero,
            p_cancel: 0.0,
        };
        let make_trip = |idx: u32, id: &str, is_ld: bool, stops: Vec<u32>, arr: Vec<i32>, dep: Vec<i32>| {
            let n = stops.len();
            Trip {
                idx,
                internal_id: format!("rv:{id}"),
                raw_trip_id: id.to_string(),
                feed: "rv".into(),
                route_short: "S3".into(),
                train_cat: "S".into(),
                line_clean: "S3".into(),
                is_long_distance: is_ld,
                service_day_offset: 0,
                stop_child_ids: stops.iter().map(|s| format!("S{s}")).collect(),
                stop_indices: stops,
                stop_coords: vec![(49.2, 8.3); n],
                arr_mins: arr,
                dep_mins: dep,
                next_corridor_dep_gap_mins: vec![u16::MAX; n],
                dists: vec![base.clone(); n],
            }
        };

        let active_trip = make_trip(0, "T_ACT", false, vec![0, 1, 2, 3], vec![469, 491, 506, 560], vec![469, 491, 509, 560]);
        let done_trip = make_trip(1, "T_DONE", false, vec![0, 1], vec![450, 470], vec![450, 470]);
        let fut_trip = make_trip(2, "T_FUT", true, vec![2, 3], vec![600, 640], vec![602, 640]);
        let tt = DayTimetable {
            date_str: "2026-12-17".into(),
            is_weekend: false,
            stations: vec![
                make_station(0, "S0", "Germersheim"),
                make_station(1, "S1", "Schifferstadt"),
                make_station(2, "S2", "Mannheim Hbf"),
                make_station(3, "S3", "Karlsruhe Hbf"),
            ],
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 4],
            gtfs_id_to_station: HashMap::new(),
            trips: vec![active_trip, done_trip, fut_trip],
            raw_trip_to_indices: HashMap::new(),
            connections: Vec::new(),
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: HashSet::new(),
        };

        let mut prev = LiveOverlay {
            date_str: "2026-12-17".into(),
            feed_local_min: Some(540), // 09:00
            matched_trips: 3,
            delayed_trips: 3,
            ..Default::default()
        };
        prev.by_trip_idx.insert(
            0,
            TripLiveStatus {
                delay_min: Some(4),
                canceled: false,
                is_simulated: false,
                source: "live".into(),
                stop_arr_delays: HashMap::from([(1, 3), (2, 5), (3, 9)]),
                stop_dep_delays: HashMap::from([(1, 4), (2, 6), (3, 9)]),
                skipped_stops: HashSet::from([1]),
            },
        );
        prev.by_trip_idx.insert(
            1,
            TripLiveStatus {
                delay_min: Some(2),
                canceled: false,
                is_simulated: false,
                source: "live".into(),
                stop_arr_delays: HashMap::from([(1, 2)]),
                stop_dep_delays: HashMap::new(),
                skipped_stops: HashSet::new(),
            },
        );
        prev.by_trip_idx.insert(
            2,
            TripLiveStatus {
                delay_min: Some(12),
                canceled: false,
                is_simulated: false,
                source: "live".into(),
                stop_arr_delays: HashMap::from([(2, 12)]),
                stop_dep_delays: HashMap::from([(2, 12)]),
                skipped_stops: HashSet::new(),
            },
        );

        let mut cur = LiveOverlay {
            date_str: "2026-12-17".into(),
            feed_local_min: Some(555), // 09:15
            matched_trips: 1,
            delayed_trips: 0,
            ..Default::default()
        };
        cur.by_trip_idx.insert(
            0,
            TripLiveStatus {
                delay_min: Some(0),
                canceled: false,
                is_simulated: false,
                source: "live".into(),
                stop_arr_delays: HashMap::from([(2, 0)]), // fresh explicit 0 at S2 must win over prev=5
                stop_dep_delays: HashMap::new(),
                skipped_stops: HashSet::new(),
            },
        );
        cur.retain_passed_stops_from(&prev, &tt);

        let st0 = &cur.by_trip_idx[&0];
        assert_eq!(st0.stop_arr_delays.get(&1), Some(&3)); // pruned S1 (08:11+3=494 <= 557) retained
        assert_eq!(st0.stop_dep_delays.get(&1), Some(&4));
        assert!(st0.skipped_stops.contains(&1));
        assert_eq!(st0.stop_arr_delays.get(&2), Some(&0)); // fresh explicit 0 at S2 kept over prev=5
        assert_eq!(st0.stop_dep_delays.get(&2), Some(&6)); // S2 dep (08:29+6=515 <= 557) retained
        assert_eq!(st0.stop_arr_delays.get(&3), None); // S3 is future (09:20+9=569 > 557), never carried over!
        assert!(cur.by_trip_idx.contains_key(&1)); // finished T_DONE retained
        assert!(!cur.by_trip_idx.contains_key(&2)); // future T_FUT not retained
        assert_eq!(cur.matched_trips, 2);
        assert_eq!(cur.delayed_trips, 2);

        // Simulated stops/trips must never carry over
        prev.by_trip_idx.get_mut(&1).unwrap().is_simulated = true;
        let mut cur_no_sim = LiveOverlay {
            date_str: "2026-12-17".into(),
            feed_local_min: Some(555),
            ..Default::default()
        };
        cur_no_sim.retain_passed_stops_from(&prev, &tt);
        assert!(!cur_no_sim.by_trip_idx.contains_key(&1));

        // Cross-day rollover must NOT retain anything from yesterday
        let mut next_day = LiveOverlay {
            date_str: "2026-12-18".into(),
            feed_local_min: Some(15),
            ..Default::default()
        };
        next_day.retain_passed_stops_from(&cur, &tt);
        assert!(next_day.by_trip_idx.is_empty());
    }

    #[test]
    fn test_rtrp_event_contradicts_imminent_live_rejects_ghost_mean() {
        use crate::rtrp::{quantize_pmf_q16, FLAG_ARRIVAL, FLAG_DEPARTURE, FLAG_HAS_D_OBS, RTRP_RANK_R};
        // Build an RTRP event whose d_obs=2 (backfilled) but predicted mean=18.0 (overdue ghost artifact)
        let mut pmf = [0.0f64; 20];
        pmf[9] = 1.0; // bin center 18.0m
        let ev = RtrpEventRecord {
            stop_seq: 0,
            flags: FLAG_ARRIVAL | FLAG_DEPARTURE | FLAG_HAS_D_OBS,
            p_cancel: 0.0,
            pmf_q16: quantize_pmf_q16(&pmf),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 2,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        // Immediate / elapsed stop (horizon <= 5m) with live <= 2m -> MUST reject!
        assert!(rtrp_event_contradicts_imminent_live(&ev, Some(0), Some(0.0)));
        assert!(rtrp_event_contradicts_imminent_live(&ev, Some(2), Some(4.5)));
        // Far horizon (60m away) -> preserves ML foresight
        assert!(!rtrp_event_contradicts_imminent_live(&ev, Some(0), Some(60.0)));
        // If live delay already jumped to 12m, don't reject 18m prediction
        assert!(!rtrp_event_contradicts_imminent_live(&ev, Some(12), Some(1.0)));
    }

    #[test]
    fn test_retain_passed_stops_does_not_resurrect_stale_delay_after_disruption() {
        let mk_st = |idx: u32, id: &str| Station {
            idx,
            gtfs_id: id.to_string(),
            name: id.to_string(),
            raw_name: id.to_string(),
            norm_name: norm_station(id),
            station_key: None,
            hub_id: idx,
            hub_name: id.to_string(),
            zone_label: None,
            lat: 52.5,
            lon: 13.4,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 2,
            rho: 0.1,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let stations = vec![mk_st(0, "S0"), mk_st(1, "S1"), mk_st(2, "S2"), mk_st(3, "S3")];
        let mut gtfs_id_to_station = HashMap::new();
        for (i, s) in stations.iter().enumerate() {
            gtfs_id_to_station.insert(s.gtfs_id.clone(), i as u32);
        }
        let trip = Trip {
            idx: 0,
            internal_id: "rv:x1t7".into(),
            raw_trip_id: "x1t7".into(),
            feed: "rv",
            route_short: "S2".into(),
            train_cat: "S".into(),
            line_clean: "S2".into(),
            is_long_distance: false,
            service_day_offset: 0,
            stop_indices: vec![0, 1, 2, 3],
            stop_coords: vec![(52.5, 13.4); 4],
            stop_child_ids: vec!["S0".into(), "S1".into(), "S2".into(), "S3".into()],
            arr_mins: vec![965, 970, 974, 980],
            dep_mins: vec![965, 970, 975, 980],
            next_corridor_dep_gap_mins: vec![20; 4],
            dists: {
                let mut pmf = [0.0f32; NUM_BINS];
                pmf[0] = 1.0;
                vec![DelayDist { pmf, p_cancel: 0.0 }; 4]
            },
        };
        let tt = DayTimetable {
            date_str: "2026-12-17".into(),
            is_weekend: false,
            stations,
            hubs: vec![],
            gtfs_id_to_station,
            footpaths: vec![vec![]; 4],
            trips: vec![trip],
            raw_trip_to_indices: HashMap::new(),
            connections: vec![],
            static_fwd_all: vec![],
            static_bwd_all: vec![],
            static_fwd_reg: vec![],
            static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };

        let mut prev = LiveOverlay {
            date_str: "2026-12-17".into(),
            feed_local_min: Some(966),
            matched_trips: 1,
            ..Default::default()
        };
        prev.by_trip_idx.insert(
            0,
            TripLiveStatus {
                delay_min: None,
                canceled: false,
                is_simulated: false,
                source: "live".into(),
                stop_arr_delays: HashMap::from([(0, 1), (1, 1), (2, 1), (3, 1)]),
                stop_dep_delays: HashMap::from([(0, 1), (1, 1), (2, 1), (3, 1)]),
                skipped_stops: HashSet::new(),
            },
        );

        // Case A: at now_min=990, S1 dep=970+57=1027 is unpassed (> 992), S2 delta-omitted.
        let mut cur_990 = LiveOverlay {
            date_str: "2026-12-17".into(),
            feed_local_min: Some(990),
            matched_trips: 1,
            ..Default::default()
        };
        cur_990.by_trip_idx.insert(
            0,
            TripLiveStatus {
                delay_min: None,
                canceled: false,
                is_simulated: false,
                source: "live".into(),
                stop_arr_delays: HashMap::from([(1, 56), (3, 56)]),
                stop_dep_delays: HashMap::from([(1, 57), (3, 56)]),
                skipped_stops: HashSet::new(),
            },
        );
        cur_990.retain_passed_stops_from(&prev, &tt);
        assert_eq!(cur_990.by_trip_idx[&0].stop_arr_delays.get(&2), None);
        assert_eq!(cur_990.by_trip_idx[&0].stop_dep_delays.get(&2), None);
        assert_eq!(cur_990.stop_arr_delay_at(&tt, 0, 2), Some(57));

        // Case B: even at now_min=1030 when S1 eff_dep=1027 <= 1032, S2 stale arr=974+1=975 < 1027 must NOT resurrect!
        let mut cur_1030 = LiveOverlay {
            date_str: "2026-12-17".into(),
            feed_local_min: Some(1030),
            matched_trips: 1,
            ..Default::default()
        };
        cur_1030.by_trip_idx.insert(
            0,
            TripLiveStatus {
                delay_min: None,
                canceled: false,
                is_simulated: false,
                source: "live".into(),
                stop_arr_delays: HashMap::from([(1, 56), (3, 56)]),
                stop_dep_delays: HashMap::from([(1, 57), (3, 56)]),
                skipped_stops: HashSet::new(),
            },
        );
        cur_1030.retain_passed_stops_from(&prev, &tt);
        assert_eq!(cur_1030.by_trip_idx[&0].stop_arr_delays.get(&2), None);
        assert_eq!(cur_1030.by_trip_idx[&0].stop_dep_delays.get(&2), None);
        assert_eq!(cur_1030.stop_arr_delay_at(&tt, 0, 2), Some(57));
    }

    #[test]
    fn test_rtrp_event_contradicts_post_passage_live() {
        use crate::rtrp::{quantize_pmf_q16, FLAG_ARRIVAL, FLAG_HAS_D_OBS, RTRP_RANK_R};
        let mut pmf = [0.0f64; 20];
        pmf[4] = 1.0; // bin center ~5.0m
        let ev = RtrpEventRecord {
            stop_seq: 17,
            flags: FLAG_ARRIVAL | FLAG_HAS_D_OBS,
            p_cancel: 0.004,
            pmf_q16: quantize_pmf_q16(&pmf),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 0,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let tt = DayTimetable {
            date_str: "2026-12-17".into(),
            is_weekend: false,
            stations: vec![],
            hubs: vec![],
            gtfs_id_to_station: HashMap::new(),
            footpaths: vec![],
            trips: vec![],
            raw_trip_to_indices: HashMap::new(),
            connections: vec![],
            static_fwd_all: vec![],
            static_bwd_all: vec![],
            static_fwd_reg: vec![],
            static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };
        let live = LiveOverlay {
            date_str: "2026-12-17".into(),
            feed_local_date: Some("2026-12-17".into()),
            feed_local_min: Some(987),
            ..Default::default()
        };
        // arr=974, live_obs=1 => realized=975, now=987 (> 975+2), |5.0 - 1.0| >= 3.0 => contradicts!
        assert!(live.rtrp_event_contradicts_for_event(&tt, &ev, Some(1), 974));
        // Still future (now=970) => keep RTRP forecast
        let future_live = LiveOverlay {
            date_str: "2026-12-17".into(),
            feed_local_date: Some("2026-12-17".into()),
            feed_local_min: Some(970),
            ..Default::default()
        };
        assert!(!future_live.rtrp_event_contradicts_for_event(&tt, &ev, Some(1), 974));
    }

    #[test]
    fn test_decode_gtfs_rt_matches_next_day_plus_one_trips_without_overwriting_today() {
        use crate::delay_model::norm_station;
        use crate::gtfs::{Station, Trip};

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
            daily_departures: 10,
            min_transfer_min: 4,
            floor_transfer_min: 2,
            rho: 0.1,
            avg_added_delay: 0.0,
            avg_delay: 0.0,
            p_gt5: 0.0,
            cancel_rate: 0.0,
        };
        let mut pmf = [0.0f32; NUM_BINS];
        pmf[0] = 1.0;
        let dz = DelayDist { pmf, p_cancel: 0.0 };
        let stations = vec![mk_st(0, "S0"), mk_st(1, "S1")];
        let gtfs_id_to_station = HashMap::from([("S0".into(), 0), ("S1".into(), 1)]);
        let trips = vec![
            Trip {
                idx: 0,
                internal_id: "rv:11pv0".into(),
                raw_trip_id: "11pv0".into(),
                feed: "rv",
                route_short: "RE".into(),
                train_cat: "RE".into(),
                line_clean: "RE".into(),
                is_long_distance: false,
                service_day_offset: 0,
                stop_indices: vec![0, 1],
                stop_coords: vec![(50.0, 8.0); 2],
                stop_child_ids: vec!["S0".into(), "S1".into()],
                arr_mins: vec![30, 60],
                dep_mins: vec![30, 60],
                next_corridor_dep_gap_mins: vec![60; 2],
                dists: vec![dz.clone(); 2],
            },
            Trip {
                idx: 1,
                internal_id: "rv:11pv0+1".into(),
                raw_trip_id: "11pv0".into(),
                feed: "rv",
                route_short: "RE".into(),
                train_cat: "RE".into(),
                line_clean: "RE".into(),
                is_long_distance: false,
                service_day_offset: 1440,
                stop_indices: vec![0, 1],
                stop_coords: vec![(50.0, 8.0); 2],
                stop_child_ids: vec!["S0".into(), "S1".into()],
                arr_mins: vec![1470, 1500],
                dep_mins: vec![1470, 1500],
                next_corridor_dep_gap_mins: vec![60; 2],
                dists: vec![dz; 2],
            },
        ];
        let tt = DayTimetable {
            date_str: "2026-12-17".into(),
            is_weekend: false,
            stations,
            hubs: vec![],
            gtfs_id_to_station,
            footpaths: vec![vec![]; 2],
            trips,
            raw_trip_to_indices: HashMap::from([("11pv0".into(), vec![0, 1])]),
            connections: vec![],
            static_fwd_all: vec![],
            static_bwd_all: vec![],
            static_fwd_reg: vec![],
            static_bwd_reg: vec![],
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: Default::default(),
        };

        let feed = FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".into(),
                incrementality: Some(0),
                timestamp: Some(1797543014), // 2026-12-17 22:30 CET
            },
            entity: vec![FeedEntity {
                id: "11pv0tu".into(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some("11pv0".into()),
                        start_time: None,
                        start_date: Some("20261218".into()),
                        schedule_relationship: Some(0),
                        route_id: None,
                    },
                    stop_time_update: vec![
                        StopTimeUpdate {
                            stop_sequence: Some(0),
                            arrival: None,
                            departure: None,
                            stop_id: Some("S0".into()),
                            schedule_relationship: Some(1),
                        },
                        StopTimeUpdate {
                            stop_sequence: Some(1),
                            arrival: None,
                            departure: None,
                            stop_id: Some("S1".into()),
                            schedule_relationship: Some(1),
                        },
                    ],
                    timestamp: None,
                    delay: None,
                }),
            }],
        };

        let ov = LiveOverlay::decode_gtfs_rt_bytes(&feed.encode_to_vec(), &tt, "test")
            .expect("decode");
        assert!(!ov.is_stop_skipped(&tt, 0, 0), "Today's service_day_offset=0 trip must stay untouched");
        assert!(ov.is_stop_skipped(&tt, 1, 0), "+1 next-day trip (service_day_offset=1440) must apply 20261218 SKIPPED stops");
        assert!(ov.is_stop_skipped(&tt, 1, 1));
    }

    #[test]
    fn test_merge_openboards_overlay_freshness_submin_plat_and_cancel() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = DelayModel::load(&root.join("data/processed/delay_model.json")).expect("load model");
        let make_station = |idx: u32, id: &str, name: &str, sk: &str| Station {
            idx,
            gtfs_id: id.to_string(),
            name: name.to_string(),
            raw_name: name.to_string(),
            norm_name: norm_station(name),
            station_key: Some(sk.to_string()),
            hub_id: idx,
            hub_name: name.to_string(),
            zone_label: None,
            lat: 50.1,
            lon: 8.6,
            daily_departures: 100,
            min_transfer_min: 5,
            floor_transfer_min: 3,
            rho: 0.2,
            avg_added_delay: 0.5,
            avg_delay: 2.0,
            p_gt5: 0.1,
            cancel_rate: 0.01,
        };
        let stations = vec![
            make_station(0, "10d9", "Frankfurt (Main) Hbf", "frankfurt main hbf"),
            make_station(1, "11gs", "Mannheim Hbf", "mannheim hbf"),
        ];
        let gtfs_id_to_station = HashMap::from([("10d9".into(), 0), ("11gs".into(), 1)]);
        let mut base_pmf = [0.0f32; NUM_BINS];
        base_pmf[0] = 1.0;
        let base_dist = DelayDist { pmf: base_pmf, p_cancel: 0.0 };
        let trips = vec![
            Trip {
                idx: 0,
                internal_id: "fv:ICE500".into(),
                raw_trip_id: "ICE_500".into(),
                feed: "fv",
                route_short: "ICE 500".into(),
                train_cat: "ICE".into(),
                line_clean: "ICE500".into(),
                is_long_distance: true,
                service_day_offset: 0,
                stop_indices: vec![0, 1],
                stop_coords: vec![(50.1, 8.6), (49.48, 8.47)],
                stop_child_ids: vec!["10d9".into(), "11gs".into()],
                arr_mins: vec![600, 640],
                dep_mins: vec![602, 642],
                next_corridor_dep_gap_mins: vec![30, 30],
                dists: vec![base_dist.clone(), base_dist.clone()],
            },
            Trip {
                idx: 1,
                internal_id: "rv:RE42".into(),
                raw_trip_id: "RE_4201".into(),
                feed: "rv",
                route_short: "RE 42".into(),
                train_cat: "RE".into(),
                line_clean: "RE42".into(),
                is_long_distance: false,
                service_day_offset: 0,
                stop_indices: vec![0, 1],
                stop_coords: vec![(50.1, 8.6), (49.48, 8.47)],
                stop_child_ids: vec!["10d9".into(), "11gs".into()],
                arr_mins: vec![610, 655],
                dep_mins: vec![612, 657],
                next_corridor_dep_gap_mins: vec![60, 60],
                dists: vec![base_dist.clone(), base_dist],
            },
        ];
        let tt = DayTimetable {
            date_str: "2026-12-20".into(),
            is_weekend: false,
            stations,
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 2],
            gtfs_id_to_station,
            trips,
            raw_trip_to_indices: HashMap::new(),
            connections: Vec::new(),
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: HashSet::new(),
        };
        let _ = model;

        let now_ts = 1_766_220_000i64;
        let mut live = LiveOverlay {
            date_str: "2026-12-20".into(),
            last_refresh_source: "live:realtime.gtfs.de".into(),
            matched_trips: 1,
            delayed_trips: 1,
            by_trip_idx: HashMap::from([(
                0u32,
                TripLiveStatus {
                    delay_min: Some(2),
                    canceled: false,
                    is_simulated: false,
                    source: "live:realtime.gtfs.de".into(),
                    stop_arr_delays: HashMap::from([(0, 2)]),
                    stop_dep_delays: HashMap::from([(0, 2)]),
                    skipped_stops: HashSet::new(),
                },
            )]),
            ..Default::default()
        };

        let req = OpenBoardsOverlayRequest {
            captured_ts: now_ts,
            max_age_secs: 21_600, // Caller tries 6h backfill -> server must clamp to 120s!
            source: Some("openboards:fast".into()),
            records: vec![
                // Fresh sub-minute REAL delay + platform change on ICE 500 at Frankfurt (matched by station_key!)
                OpenBoardsOverlayRecord {
                    eva: "8000105".into(),
                    station_key: Some("frankfurt main hbf".into()),
                    cat: "ICE".into(),
                    train_num: "00500".into(),
                    sched_min: 600,
                    delay_min: Some(6.4),
                    is_canceled: false,
                    platform_planned: "7".into(),
                    platform_actual: "9".into(),
                    time_type: "REAL".into(),
                    board: Some("arrivals".into()),
                    updated_ts: now_ts - 30,
                },
                // Stale record (180s old > 120s cap) -> MUST be rejected
                OpenBoardsOverlayRecord {
                    eva: "8000105".into(),
                    station_key: Some("frankfurt main hbf".into()),
                    cat: "ICE".into(),
                    train_num: "500".into(),
                    sched_min: 602,
                    delay_min: Some(99.0),
                    is_canceled: true,
                    platform_planned: "7".into(),
                    platform_actual: "12".into(),
                    time_type: "REAL".into(),
                    board: Some("departures".into()),
                    updated_ts: now_ts - 180,
                },
                // Missing trip RV RE 4201 with stop-scoped cancel at Frankfurt
                OpenBoardsOverlayRecord {
                    eva: "8000105".into(),
                    station_key: Some("frankfurt main hbf".into()),
                    cat: "RB".into(), // test RE<->RB family match with exact train_num
                    train_num: "4201".into(),
                    sched_min: 610,
                    delay_min: Some(0.0),
                    is_canceled: true,
                    platform_planned: "4".into(),
                    platform_actual: "4".into(),
                    time_type: "REAL".into(),
                    board: Some("arrivals".into()),
                    updated_ts: now_ts - 20,
                },
            ],
        };

        let stats = live.merge_openboards_overlay(&tt, &req, now_ts);
        assert_eq!(stats.effective_max_age_secs, OPENBOARDS_MAX_AGE_SECS);
        assert_eq!(stats.accepted_fresh, 2);
        assert_eq!(stats.rejected_stale, 1);
        assert_eq!(stats.filled_missing_trips, 1);
        assert_eq!(stats.added_cancels, 1);
        assert_eq!(live.by_trip_idx[&0].stop_arr_delays[&0], 6);
        assert_eq!(live.by_trip_idx[&0].stop_dep_delays[&0], 2); // stale 180s dep rejected!
        assert!(!live.by_trip_idx[&0].canceled);
        assert_eq!(live.stop_delay_submin_at(&tt, 0, 0), Some(6.4));
        assert_eq!(live.live_track_at(&tt, 0, 0), Some("9"));
        assert_eq!(live.stop_source_at(&tt, 0, 0), Some("openboards:real"));
        assert!(live.by_trip_idx[&0].source.contains("openboards"));
        // Missing RE 4201 inserted with stop-scoped skip (not full-trip cancel since stop 1 isn't canceled)
        assert!(live.by_trip_idx[&1].skipped_stops.contains(&0));
        assert!(!live.by_trip_idx[&1].canceled);
        assert_eq!(live.stop_source_at(&tt, 1, 0), Some("openboards:cancel"));
        assert_eq!(live.matched_trips, 2);
        assert_eq!(live.openboards_source.as_deref(), Some("openboards:fast"));
        assert_eq!(live.openboards_matched_stops, 2);
        // Existing GTFS-RT trip-level delay_min=2 must NOT be clobbered by single-stop REAL delay=6.4.
        assert_eq!(live.by_trip_idx[&0].delay_min, Some(2));

        // UTF-8 multi-byte prefix before trailing digits must never panic.
        assert_eq!(trailing_digits_norm("Süd123"), Some("123".to_string()));
        assert_eq!(trailing_digits_norm("München–0045"), Some("45".to_string()));
        assert_eq!(trailing_digits_norm("ICE"), None);

        // Re-sending same stop with reverted platform (7 -> 7) must clear old overridden platform (9 -> 7),
        // and must NOT double-count openboards_matched_stops.
        let req_revert = OpenBoardsOverlayRequest {
            captured_ts: now_ts + 5,
            max_age_secs: 60,
            source: Some("openboards:fast".into()),
            records: vec![OpenBoardsOverlayRecord {
                eva: "8000105".into(),
                station_key: Some("frankfurt main hbf".into()),
                cat: "ICE".into(),
                train_num: "500".into(),
                sched_min: 600,
                delay_min: Some(6.4),
                is_canceled: false,
                platform_planned: "7".into(),
                platform_actual: "7".into(),
                time_type: "REAL".into(),
                board: Some("arrivals".into()),
                updated_ts: now_ts + 2,
            }],
        };
        live.merge_openboards_overlay(&tt, &req_revert, now_ts + 5);
        assert_eq!(live.live_track_at(&tt, 0, 0), Some("7"));
        assert_eq!(live.openboards_matched_stops, 2);
    }

    #[test]
    fn test_merge_openboards_overlay_recovery_decrements_delayed_trips() {
        let mut base_pmf = [0.0f32; NUM_BINS];
        base_pmf[0] = 1.0;
        let base_dist = DelayDist { pmf: base_pmf, p_cancel: 0.0 };
        let tt = DayTimetable {
            date_str: "2026-12-20".into(),
            is_weekend: false,
            stations: vec![Station {
                idx: 0,
                gtfs_id: "8000105::a".into(),
                name: "Frankfurt (Main) Hbf".into(),
                raw_name: "Frankfurt (Main) Hbf".into(),
                norm_name: norm_station("Frankfurt (Main) Hbf"),
                station_key: Some("frankfurt main hbf".into()),
                hub_id: 0,
                hub_name: "Frankfurt (Main) Hbf".into(),
                zone_label: None,
                lat: 50.1,
                lon: 8.6,
                daily_departures: 100,
                min_transfer_min: 5,
                floor_transfer_min: 3,
                rho: 0.2,
                avg_added_delay: 0.5,
                avg_delay: 2.0,
                p_gt5: 0.1,
                cancel_rate: 0.01,
            }],
            hubs: Vec::new(),
            footpaths: vec![Vec::new(); 1],
            gtfs_id_to_station: HashMap::from([("8000105::a".into(), 0)]),
            trips: vec![Trip {
                idx: 0,
                internal_id: "fv:ice777".into(),
                raw_trip_id: "ICE_Süd00777".into(),
                feed: "fv".into(),
                route_short: "ICE 777".into(),
                train_cat: "ICE".into(),
                line_clean: "ICE 777".into(),
                is_long_distance: true,
                service_day_offset: 0,
                stop_indices: vec![0],
                stop_coords: vec![(50.1, 8.6)],
                stop_child_ids: vec!["8000105::a".into()],
                arr_mins: vec![600],
                dep_mins: vec![600],
                next_corridor_dep_gap_mins: vec![30],
                dists: vec![base_dist],
            }],
            raw_trip_to_indices: HashMap::new(),
            connections: Vec::new(),
            static_fwd_all: Vec::new(),
            static_bwd_all: Vec::new(),
            static_fwd_reg: Vec::new(),
            static_bwd_reg: Vec::new(),
            systemanschluss_cfg: Default::default(),
            hub_platforms_cfg: Default::default(),
            kopfbahnhof_keys: HashSet::new(),
        };
        let now_ts = 1_766_220_000i64;
        let mut live = LiveOverlay {
            date_str: "2026-12-20".into(),
            matched_trips: 1,
            delayed_trips: 1,
            by_trip_idx: HashMap::from([(
                0u32,
                TripLiveStatus {
                    delay_min: Some(0),
                    canceled: false,
                    is_simulated: false,
                    source: "live:realtime.gtfs.de".into(),
                    stop_arr_delays: HashMap::from([(0, 5)]),
                    stop_dep_delays: HashMap::from([(0, 5)]),
                    skipped_stops: HashSet::new(),
                },
            )]),
            ..Default::default()
        };
        let req = OpenBoardsOverlayRequest {
            captured_ts: now_ts,
            max_age_secs: 60,
            source: Some("openboards:fast".into()),
            records: vec![OpenBoardsOverlayRecord {
                eva: "8000105".into(),
                station_key: Some("frankfurt main hbf".into()),
                cat: "ICE".into(),
                train_num: "777".into(),
                sched_min: 600,
                delay_min: Some(0.0),
                is_canceled: false,
                platform_planned: "7".into(),
                platform_actual: "7".into(),
                time_type: "REAL".into(),
                board: None,
                updated_ts: now_ts - 5,
            }],
        };
        let stats = live.merge_openboards_overlay(&tt, &req, now_ts);
        assert_eq!(stats.matched_stops, 1);
        assert_eq!(live.by_trip_idx[&0].stop_arr_delays[&0], 0);
        assert_eq!(live.by_trip_idx[&0].stop_dep_delays[&0], 0);
        assert_eq!(live.delayed_trips, 0);
    }
}
