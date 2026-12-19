use crate::delay_model::{norm_station, DelayDist, DelayModel};
use chrono::{Datelike, Duration, NaiveDate};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use unicode_normalization::UnicodeNormalization;
use zip::ZipArchive;

#[derive(Debug, Clone, Deserialize)]
pub struct ParametricWalkDefaults {
    pub base_min: f64,
    pub detour_factor: f64,
    pub walk_speed_m_per_min: f64,
    pub level_penalty_min: f64,
    pub floor_ratio: f64,
}

impl Default for ParametricWalkDefaults {
    fn default() -> Self {
        Self {
            base_min: 2.0,
            detour_factor: 1.3,
            walk_speed_m_per_min: 60.0,
            level_penalty_min: 2.0,
            floor_ratio: 0.55,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct CuratedZonePair {
    pub from_zone: String,
    pub to_zone: String,
    pub walk_min: i32,
    pub floor_min: i32,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub valid_until: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CuratedHubTransfer {
    pub same_zone_min: i32,
    pub same_zone_floor_min: i32,
    #[serde(default)]
    pub zone_same_min: HashMap<String, [i32; 2]>,
    #[serde(default)]
    pub zone_pairs: Vec<CuratedZonePair>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CrossKeyTwin {
    pub key_a: String,
    pub key_b: String,
    pub walk_min: i32,
    pub floor_min: i32,
    #[serde(default)]
    pub hub_label: Option<String>,
    #[serde(default)]
    pub label_a: Option<String>,
    #[serde(default)]
    pub label_b: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HoldPolicyEntry {
    pub max_hold_min: f64,
    pub p_le2: f64,
    pub p_2_5: f64,
    pub p_5_8: f64,
    pub p_8_10: f64,
    #[serde(default)]
    pub label: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SystemanschlussHoldsConfig {
    #[serde(default = "default_late_night_start")]
    pub late_night_start_min: i32,
    #[serde(default = "default_late_night_end")]
    pub late_night_end_min: i32,
    #[serde(default = "default_non_sys_gap")]
    pub non_system_max_gap_min: i32,
    #[serde(default)]
    pub tier1_station_keys: HashSet<String>,
    #[serde(default)]
    pub policies: HashMap<String, HoldPolicyEntry>,
}

fn default_late_night_start() -> i32 {
    1320
}
fn default_late_night_end() -> i32 {
    300
}
fn default_non_sys_gap() -> i32 {
    45
}

impl SystemanschlussHoldsConfig {
    pub fn load_default() -> Self {
        let candidates = [
            PathBuf::from("data/systemanschluss_holds.json"),
            PathBuf::from("../data/systemanschluss_holds.json"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .map(|p| p.join("data/systemanschluss_holds.json"))
                .unwrap_or_default(),
        ];
        for p in candidates {
            if p.exists() {
                if let Ok(file) = File::open(&p) {
                    if let Ok(cfg) = serde_json::from_reader::<_, Self>(BufReader::new(file)) {
                        return cfg;
                    }
                }
            }
        }
        Self::default()
    }

    pub fn evaluate_hold(
        &self,
        station_key: Option<&str>,
        next_is_ld: bool,
        next_dep_min: i32,
        next_corridor_gap_min: u16,
    ) -> Option<&HoldPolicyEntry> {
        if self.policies.is_empty() {
            return None;
        }
        let tod = next_dep_min.rem_euclid(1440);
        let is_late_night = tod >= self.late_night_start_min || tod < self.late_night_end_min;
        let gap = next_corridor_gap_min as i32;
        let gap_bkt = if is_late_night || gap >= 180 {
            "latenight_ge180m"
        } else if gap >= 90 {
            "90_179m"
        } else if gap >= self.non_system_max_gap_min {
            "45_89m"
        } else {
            "non_system_daytime"
        };
        let reg = if next_is_ld { "FV" } else { "RV" };
        let tier = if station_key.is_some_and(|k| self.tier1_station_keys.contains(k)) {
            "tier1"
        } else {
            "other"
        };
        self.policies.get(&format!("{reg}|{tier}|{gap_bkt}"))
    }

    /// Zero-allocation variant for Stage 2 DP hot loops.
    #[inline]
    pub fn evaluate_hold_fast(
        &self,
        station_key: Option<&str>,
        next_is_ld: bool,
        next_dep_min: i32,
        next_corridor_gap_min: u16,
    ) -> Option<&HoldPolicyEntry> {
        if self.policies.is_empty() {
            return None;
        }
        let tod = next_dep_min.rem_euclid(1440);
        let is_late_night = tod >= self.late_night_start_min || tod < self.late_night_end_min;
        let gap = next_corridor_gap_min as i32;
        let is_t1 = station_key.is_some_and(|k| self.tier1_station_keys.contains(k));
        let key: &'static str = match (next_is_ld, is_t1) {
            (true, true) => {
                if is_late_night || gap >= 180 {
                    "FV|tier1|latenight_ge180m"
                } else if gap >= 90 {
                    "FV|tier1|90_179m"
                } else if gap >= self.non_system_max_gap_min {
                    "FV|tier1|45_89m"
                } else {
                    "FV|tier1|non_system_daytime"
                }
            }
            (true, false) => {
                if is_late_night || gap >= 180 {
                    "FV|other|latenight_ge180m"
                } else if gap >= 90 {
                    "FV|other|90_179m"
                } else if gap >= self.non_system_max_gap_min {
                    "FV|other|45_89m"
                } else {
                    "FV|other|non_system_daytime"
                }
            }
            (false, true) => {
                if is_late_night || gap >= 180 {
                    "RV|tier1|latenight_ge180m"
                } else if gap >= 90 {
                    "RV|tier1|90_179m"
                } else if gap >= self.non_system_max_gap_min {
                    "RV|tier1|45_89m"
                } else {
                    "RV|tier1|non_system_daytime"
                }
            }
            (false, false) => {
                if is_late_night || gap >= 180 {
                    "RV|other|latenight_ge180m"
                } else if gap >= 90 {
                    "RV|other|90_179m"
                } else if gap >= self.non_system_max_gap_min {
                    "RV|other|45_89m"
                } else {
                    "RV|other|non_system_daytime"
                }
            }
        };
        self.policies.get(key)
    }

    #[inline]
    pub fn hold_prob_for_deficit(policy: &HoldPolicyEntry, deficit: f64) -> f64 {
        if deficit <= 0.0 || deficit > policy.max_hold_min {
            return 0.0;
        }
        if deficit <= 2.0 {
            policy.p_le2
        } else if deficit <= 5.0 {
            policy.p_2_5
        } else if deficit <= 8.0 {
            policy.p_5_8
        } else {
            policy.p_8_10
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChildPlatformInfo {
    pub hub: String,
    pub track: String,
    pub island: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct HubPlatformsConfig {
    #[serde(default = "default_sp_walk")]
    pub same_platform_walk_min: i32,
    #[serde(default = "default_sp_floor")]
    pub same_platform_floor_min: i32,
    #[serde(default = "default_si_walk")]
    pub same_island_walk_min: i32,
    #[serde(default = "default_si_floor")]
    pub same_island_floor_min: i32,
    #[serde(default = "default_swap_pen")]
    pub platform_swap_penalty_min: f64,
    #[serde(default)]
    pub p_swap_by_hub_cat: HashMap<String, HashMap<String, f64>>,
    #[serde(default)]
    pub child_platforms: HashMap<String, ChildPlatformInfo>,
}

fn default_sp_walk() -> i32 {
    2
}
fn default_sp_floor() -> i32 {
    1
}
fn default_si_walk() -> i32 {
    2
}
fn default_si_floor() -> i32 {
    2
}
fn default_swap_pen() -> f64 {
    3.0
}

impl HubPlatformsConfig {
    pub fn load_default() -> Self {
        let candidates = [
            PathBuf::from("data/hub_platforms.json"),
            PathBuf::from("../data/hub_platforms.json"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .map(|p| p.join("data/hub_platforms.json"))
                .unwrap_or_default(),
        ];
        for p in candidates {
            if p.exists() {
                if let Ok(file) = File::open(&p) {
                    if let Ok(cfg) = serde_json::from_reader::<_, Self>(BufReader::new(file)) {
                        return cfg;
                    }
                }
            }
        }
        Self::default()
    }

    pub fn p_swap(&self, hub_key: Option<&str>, cat_a: &str, cat_b: &str) -> f64 {
        let Some(hk) = hub_key else {
            return 0.0;
        };
        let Some(cats) = self.p_swap_by_hub_cat.get(hk) else {
            return 0.0;
        };
        let pa = cats.get(cat_a).copied().unwrap_or(0.0);
        let pb = cats.get(cat_b).copied().unwrap_or(0.0);
        (pa + pb - pa * pb).clamp(0.0, 0.75)
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
struct CrossBorderFile {
    #[serde(default)]
    kopfbahnhof_keys: Vec<String>,
}

pub fn load_kopfbahnhof_keys_default() -> HashSet<String> {
    let candidates = [
        PathBuf::from("data/cross_border_stations.json"),
        PathBuf::from("../data/cross_border_stations.json"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .map(|p| p.join("data/cross_border_stations.json"))
            .unwrap_or_default(),
    ];
    for p in candidates {
        if p.exists() {
            if let Ok(file) = File::open(&p) {
                if let Ok(cfg) = serde_json::from_reader::<_, CrossBorderFile>(BufReader::new(file)) {
                    return cfg.kopfbahnhof_keys.into_iter().collect();
                }
            }
        }
    }
    HashSet::new()
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct TransferTimesConfig {
    #[serde(default)]
    pub parametric_defaults: ParametricWalkDefaults,
    #[serde(default)]
    pub hubs: HashMap<String, CuratedHubTransfer>,
    #[serde(default)]
    pub cross_key_twins: Vec<CrossKeyTwin>,
}

impl TransferTimesConfig {
    pub fn load(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = File::open(path)?;
        let cfg: Self = serde_json::from_reader(BufReader::new(file))?;
        Ok(cfg)
    }

    pub fn load_default() -> Self {
        let candidates = [
            PathBuf::from("data/transfer_times.json"),
            PathBuf::from("../data/transfer_times.json"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .map(|p| p.join("data/transfer_times.json"))
                .unwrap_or_default(),
        ];
        for p in candidates {
            if p.exists() {
                if let Ok(cfg) = Self::load(&p) {
                    return cfg;
                }
            }
        }
        Self::default()
    }

    pub fn same_zone_transfer(&self, station_key: Option<&str>, zone: Option<&str>) -> Option<(i32, i32)> {
        let hub = self.hubs.get(station_key?)?;
        if let Some(z) = zone {
            if !z.is_empty() && z != "main" {
                return hub.zone_same_min.get(z).map(|&[w, f]| (w, f));
            }
        }
        Some((hub.same_zone_min, hub.same_zone_floor_min))
    }

    pub fn curated_pair(
        &self,
        station_key: Option<&str>,
        zone_a: &str,
        zone_b: &str,
    ) -> Option<(i32, i32, Option<String>)> {
        let hub = self.hubs.get(station_key?)?;
        for zp in &hub.zone_pairs {
            let direct = zp.from_zone == zone_a && zp.to_zone == zone_b;
            let rev = zp.from_zone == zone_b && zp.to_zone == zone_a;
            if direct || rev {
                let note = match (&zp.note, &zp.valid_until) {
                    (Some(n), Some(vu)) => Some(format!("{n} (until {vu})")),
                    (Some(n), None) => Some(n.clone()),
                    _ => None,
                };
                return Some((zp.walk_min, zp.floor_min, note));
            }
        }
        None
    }

    pub fn parametric_walk(&self, dist_m: f64, is_level_change: bool) -> (i32, i32) {
        let d = &self.parametric_defaults;
        let level_pen = if is_level_change { d.level_penalty_min } else { 0.0 };
        let raw = d.base_min + (d.detour_factor * dist_m.max(0.0)) / d.walk_speed_m_per_min + level_pen;
        let walk_min = (raw.ceil() as i32).clamp(3, 25);
        let floor_min = ((walk_min as f64 * d.floor_ratio).ceil() as i32).clamp(2, walk_min);
        (walk_min, floor_min)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Footpath {
    pub to_stop: u32,
    pub walk_min: i32,
    pub floor_min: i32,
    pub is_curated: bool,
    pub note: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hub_label: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Hub {
    pub id: u32,
    pub primary_gtfs_id: String,
    pub name: String,
    pub norm_name: String,
    pub station_key: Option<String>,
    pub member_stations: Vec<u32>,
    pub daily_departures: u32,
    pub avg_added_delay: f64,
    pub avg_delay: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Station {
    pub idx: u32,
    pub gtfs_id: String,
    pub name: String,
    pub raw_name: String,
    pub norm_name: String,
    pub station_key: Option<String>,
    pub hub_id: u32,
    pub hub_name: String,
    pub zone_label: Option<String>,
    pub lat: f64,
    pub lon: f64,
    pub daily_departures: u32,
    pub min_transfer_min: i32,
    pub floor_transfer_min: i32,
    pub rho: f64,
    pub avg_added_delay: f64,
    pub avg_delay: f64,
    pub p_gt5: f64,
    pub cancel_rate: f64,
}

#[derive(Debug, Clone)]
pub struct Trip {
    pub idx: u32,
    pub internal_id: String,
    pub raw_trip_id: String,
    pub feed: &'static str, // "fv" or "rv"
    pub route_short: String,
    pub train_cat: String, // "ICE", "IC", "RE", "RB", "S"
    pub line_clean: String,
    pub is_long_distance: bool,
    pub service_day_offset: i32, // 0 for target day, 1440 for next-day overflow
    pub stop_indices: Vec<u32>,
    pub stop_coords: Vec<(f64, f64)>, // exact child platform coordinates per stop_pos
    pub stop_child_ids: Vec<String>,  // exact GTFS stop_id per stop_pos
    pub arr_mins: Vec<i32>,
    pub dep_mins: Vec<i32>,
    pub next_corridor_dep_gap_mins: Vec<u16>, // minutes until next corridor departure at same hub
    pub dists: Vec<DelayDist>,
}

#[derive(Debug, Clone, Copy)]
pub struct Connection {
    pub trip_idx: u32,
    pub leg_seq: u16, // index in trip.stop_indices (from leg_seq -> leg_seq + 1)
    pub from_stop: u32,
    pub to_stop: u32,
    pub dep_min: i32,
    pub arr_min: i32,
    pub is_long_distance: bool,
}

pub struct DayTimetable {
    pub date_str: String,
    pub is_weekend: bool,
    pub stations: Vec<Station>,
    pub hubs: Vec<Hub>,
    pub footpaths: Vec<Vec<Footpath>>,
    pub gtfs_id_to_station: HashMap<String, u32>,
    pub trips: Vec<Trip>,
    pub raw_trip_to_indices: HashMap<String, Vec<u32>>,
    pub connections: Vec<Connection>, // sorted ascending by dep_min
    pub static_fwd_all: Vec<Vec<(u32, i32)>>,
    pub static_bwd_all: Vec<Vec<(u32, i32)>>,
    pub static_fwd_reg: Vec<Vec<(u32, i32)>>,
    pub static_bwd_reg: Vec<Vec<(u32, i32)>>,
    pub systemanschluss_cfg: SystemanschlussHoldsConfig,
    pub hub_platforms_cfg: HubPlatformsConfig,
    pub kopfbahnhof_keys: HashSet<String>,
}

impl DayTimetable {
    #[inline]
    pub fn is_kopfbahnhof_stop(&self, station_idx: u32) -> bool {
        self.stations
            .get(station_idx as usize)
            .and_then(|st| st.station_key.as_deref())
            .is_some_and(|k| self.kopfbahnhof_keys.contains(k))
    }

    /// Compute `next_corridor_dep_gap_mins` per `(trip_idx, stop_pos)` in ~5 ms at daily GTFS load.
    pub fn build_corridor_dep_gaps(&mut self) {
        type CorridorBucketMap = HashMap<(u32, u32, bool), Vec<(i32, usize, usize)>>;
        let mut buckets: CorridorBucketMap = HashMap::new();
        for (ti, t) in self.trips.iter_mut().enumerate() {
            if t.next_corridor_dep_gap_mins.len() != t.stop_indices.len() {
                t.next_corridor_dep_gap_mins = vec![u16::MAX; t.stop_indices.len()];
            }
            for pos in 0..t.stop_indices.len().saturating_sub(1) {
                let u = t.stop_indices[pos];
                let v = t.stop_indices[pos + 1];
                let hub_u = self.stations.get(u as usize).map(|s| s.hub_id).unwrap_or(u);
                let hub_v = self.stations.get(v as usize).map(|s| s.hub_id).unwrap_or(v);
                if hub_u == hub_v {
                    t.next_corridor_dep_gap_mins[pos] = 0;
                    continue;
                }
                buckets
                    .entry((hub_u, hub_v, t.is_long_distance))
                    .or_default()
                    .push((t.dep_mins[pos], ti, pos));
            }
        }
        for (_key, mut deps) in buckets {
            deps.sort_unstable_by_key(|x| (x.0, x.1, x.2));
            let n = deps.len();
            for i in 0..n {
                let (d_i, ti, pos) = deps[i];
                let mut gap = u16::MAX;
                for &(d_j, _, _) in &deps[i + 1..] {
                    let diff = d_j - d_i;
                    if diff >= 5 {
                        gap = diff.min(1440) as u16;
                        break;
                    }
                }
                self.trips[ti].next_corridor_dep_gap_mins[pos] = gap;
            }
        }
    }

    /// Precompute static minimum-travel-time adjacency lists (with footpaths) for <2ms Stage 1 Dijkstra.
    pub fn build_static_adjacencies(&mut self) {
        let n = self.stations.len();
        let mut fwd_all: Vec<HashMap<u32, i32>> = vec![HashMap::new(); n];
        let mut bwd_all: Vec<HashMap<u32, i32>> = vec![HashMap::new(); n];
        let mut fwd_reg: Vec<HashMap<u32, i32>> = vec![HashMap::new(); n];
        let mut bwd_reg: Vec<HashMap<u32, i32>> = vec![HashMap::new(); n];

        for c in &self.connections {
            if c.from_stop == c.to_stop {
                continue;
            }
            let dur = (c.arr_min - c.dep_min).max(1) + 2;
            fwd_all[c.from_stop as usize]
                .entry(c.to_stop)
                .and_modify(|d| *d = (*d).min(dur))
                .or_insert(dur);
            bwd_all[c.to_stop as usize]
                .entry(c.from_stop)
                .and_modify(|d| *d = (*d).min(dur))
                .or_insert(dur);
            if !c.is_long_distance {
                fwd_reg[c.from_stop as usize]
                    .entry(c.to_stop)
                    .and_modify(|d| *d = (*d).min(dur))
                    .or_insert(dur);
                bwd_reg[c.to_stop as usize]
                    .entry(c.from_stop)
                    .and_modify(|d| *d = (*d).min(dur))
                    .or_insert(dur);
            }
        }

        for (u, fps) in self.footpaths.iter().enumerate() {
            for fp in fps {
                let v = fp.to_stop;
                if v as usize == u {
                    continue;
                }
                let w = fp.walk_min.max(1);
                for (fwd, bwd) in [(&mut fwd_all, &mut bwd_all), (&mut fwd_reg, &mut bwd_reg)] {
                    fwd[u]
                        .entry(v)
                        .and_modify(|d| *d = (*d).min(w))
                        .or_insert(w);
                    bwd[v as usize]
                        .entry(u as u32)
                        .and_modify(|d| *d = (*d).min(w))
                        .or_insert(w);
                }
            }
        }

        let to_vec = |maps: Vec<HashMap<u32, i32>>| -> Vec<Vec<(u32, i32)>> {
            maps.into_iter()
                .map(|m| {
                    let mut v: Vec<(u32, i32)> = m.into_iter().collect();
                    v.sort_unstable_by_key(|&(to, _)| to);
                    v
                })
                .collect()
        };

        self.static_fwd_all = to_vec(fwd_all);
        self.static_bwd_all = to_vec(bwd_all);
        self.static_fwd_reg = to_vec(fwd_reg);
        self.static_bwd_reg = to_vec(bwd_reg);
    }

    /// Look up footpath edge `u -> v` (returns `None` if `u == v` or no footpath exists).
    #[inline]
    pub fn find_footpath(&self, u: u32, v: u32) -> Option<&Footpath> {
        if u == v {
            return None;
        }
        self.footpaths
            .get(u as usize)?
            .iter()
            .find(|fp| fp.to_stop == v)
    }

    /// Official default walk time and physical sprint floor between `(u, v)`.
    #[inline]
    pub fn base_walk_and_floor(&self, u: u32, v: u32) -> (i32, i32, Option<&str>) {
        if u == v {
            let st = &self.stations[u as usize];
            return (st.min_transfer_min, st.floor_transfer_min.max(2), None);
        }
        if let Some(fp) = self.find_footpath(u, v) {
            return (fp.walk_min, fp.floor_min.max(2), fp.note.as_deref());
        }
        let st = &self.stations[u as usize];
        (st.min_transfer_min, st.floor_transfer_min.max(2), None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn platform_transfer_info(
        &self,
        u: u32,
        v: u32,
        alight_child_id: &str,
        board_child_id: &str,
        cat_a: &str,
        cat_b: &str,
        default_walk_min: i32,
    ) -> PlatformTransferInfo {
        if u != v {
            return PlatformTransferInfo {
                match_kind: if default_walk_min >= 6 {
                    Some("cross_island".to_string())
                } else {
                    None
                },
                walk_label: if default_walk_min >= 6 {
                    Some(format!("Cross-hall (~{default_walk_min}m)"))
                } else {
                    None
                },
                is_same_platform: false,
                is_same_island: false,
                p_swap: 0.0,
                relaxed_walk_min: None,
                relaxed_floor_min: None,
            };
        }
        let st = &self.stations[u as usize];
        let hub_key = st.station_key.as_deref();
        let cfg = &self.hub_platforms_cfg;
        let info_a = cfg.child_platforms.get(alight_child_id);
        let info_b = cfg.child_platforms.get(board_child_id);

        let same_exact_child = !alight_child_id.is_empty() && alight_child_id == board_child_id;
        let same_mapped_track = match (info_a, info_b) {
            (Some(a), Some(b)) => a.hub == b.hub && a.track == b.track,
            _ => false,
        };

        if same_exact_child || same_mapped_track {
            let mut p_sw = cfg.p_swap(hub_key, cat_a, cat_b);
            if p_sw <= 0.0 && default_walk_min >= 5 {
                p_sw = 0.04;
            }
            return PlatformTransferInfo {
                match_kind: Some("same_platform".to_string()),
                walk_label: Some("Same platform".to_string()),
                is_same_platform: true,
                is_same_island: true,
                p_swap: p_sw,
                relaxed_walk_min: Some(cfg.same_platform_walk_min),
                relaxed_floor_min: Some(cfg.same_platform_floor_min),
            };
        }

        if let (Some(a), Some(b)) = (info_a, info_b) {
            if a.hub == b.hub && a.island == b.island {
                let p_sw = cfg.p_swap(hub_key, cat_a, cat_b);
                let w = cfg.same_island_walk_min;
                return PlatformTransferInfo {
                    match_kind: Some("same_island".to_string()),
                    walk_label: Some(format!("Same island (~{w}m walk)")),
                    is_same_platform: false,
                    is_same_island: true,
                    p_swap: p_sw,
                    relaxed_walk_min: Some(w),
                    relaxed_floor_min: Some(cfg.same_island_floor_min),
                };
            }
        }

        if default_walk_min >= 6 {
            return PlatformTransferInfo {
                match_kind: Some("cross_island".to_string()),
                walk_label: Some(format!("Cross-hall (~{default_walk_min}m)")),
                is_same_platform: false,
                is_same_island: false,
                p_swap: 0.0,
                relaxed_walk_min: None,
                relaxed_floor_min: None,
            };
        }

        PlatformTransferInfo::default()
    }

    /// Zero-allocation platform-swap probability lookup for Stage 2 DP hot loops.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn platform_swap_prob_fast(
        &self,
        u: u32,
        v: u32,
        alight_child_id: &str,
        board_child_id: &str,
        cat_a: &str,
        cat_b: &str,
        default_walk_min: i32,
    ) -> f64 {
        if u != v {
            return 0.0;
        }
        let cfg = &self.hub_platforms_cfg;
        let hub_key = self.stations[u as usize].station_key.as_deref();
        let info_a = cfg.child_platforms.get(alight_child_id);
        let info_b = cfg.child_platforms.get(board_child_id);
        let same_exact_child = !alight_child_id.is_empty() && alight_child_id == board_child_id;
        let same_mapped_track = match (info_a, info_b) {
            (Some(a), Some(b)) => a.hub == b.hub && a.track == b.track,
            _ => false,
        };
        if same_exact_child || same_mapped_track {
            let mut p_sw = cfg.p_swap(hub_key, cat_a, cat_b);
            if p_sw <= 0.0 && default_walk_min >= 5 {
                p_sw = 0.04;
            }
            return p_sw;
        }
        if let (Some(a), Some(b)) = (info_a, info_b) {
            if a.hub == b.hub && a.island == b.island {
                return cfg.p_swap(hub_key, cat_a, cat_b);
            }
        }
        0.0
    }
}

#[derive(Debug, Clone, Default)]
pub struct PlatformTransferInfo {
    pub match_kind: Option<String>,
    pub walk_label: Option<String>,
    pub is_same_platform: bool,
    pub is_same_island: bool,
    pub p_swap: f64,
    pub relaxed_walk_min: Option<i32>,
    pub relaxed_floor_min: Option<i32>,
}

pub struct StaticFeeds {
    pub fv_bytes: Vec<u8>,
    pub rv_bytes: Vec<u8>,
    pub min_date: Option<NaiveDate>,
    pub max_date: Option<NaiveDate>,
    pub fv_crc32: u32,
    pub rv_crc32: u32,
    pub loaded_at_ts: i64,
}

fn parse_gtfs_yyyymmdd(s: &str) -> Option<NaiveDate> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    NaiveDate::parse_from_str(trimmed, "%Y%m%d").ok()
}

fn scan_feed_calendar_bounds(
    bytes: &[u8],
    min_date: &mut Option<NaiveDate>,
    max_date: &mut Option<NaiveDate>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut update_bounds = |d: NaiveDate| {
        *min_date = Some(match *min_date {
            Some(cur) => cur.min(d),
            None => d,
        });
        *max_date = Some(match *max_date {
            Some(cur) => cur.max(d),
            None => d,
        });
    };

    let mut zip = ZipArchive::new(std::io::Cursor::new(bytes))?;
    if let Ok(file) = zip.by_name("calendar.txt") {
        let mut rdr = csv::Reader::from_reader(BufReader::new(file));
        let headers = rdr.headers()?.clone();
        let i_start = headers.iter().position(|h| h == "start_date");
        let i_end = headers.iter().position(|h| h == "end_date");
        for rec in rdr.records() {
            let rec = rec?;
            if let Some(d) = i_start.and_then(|i| rec.get(i)).and_then(parse_gtfs_yyyymmdd) {
                update_bounds(d);
            }
            if let Some(d) = i_end.and_then(|i| rec.get(i)).and_then(parse_gtfs_yyyymmdd) {
                update_bounds(d);
            }
        }
    }
    if let Ok(file) = zip.by_name("calendar_dates.txt") {
        let mut rdr = csv::Reader::from_reader(BufReader::new(file));
        let headers = rdr.headers()?.clone();
        let i_exc = headers.iter().position(|h| h == "exception_type").unwrap_or(1);
        let i_date = headers.iter().position(|h| h == "date").unwrap_or(2);
        for rec in rdr.records() {
            let rec = rec?;
            let exc = rec.get(i_exc).unwrap_or("").trim();
            if exc == "1" {
                if let Some(d) = rec.get(i_date).and_then(parse_gtfs_yyyymmdd) {
                    update_bounds(d);
                }
            }
        }
    }
    Ok(())
}

impl StaticFeeds {
    pub fn from_bytes(fv_bytes: Vec<u8>, rv_bytes: Vec<u8>) -> Result<Self, Box<dyn std::error::Error>> {
        let mut min_date = None;
        let mut max_date = None;
        scan_feed_calendar_bounds(&fv_bytes, &mut min_date, &mut max_date)?;
        scan_feed_calendar_bounds(&rv_bytes, &mut min_date, &mut max_date)?;
        let fv_crc32 = crc32fast::hash(&fv_bytes);
        let rv_crc32 = crc32fast::hash(&rv_bytes);
        let loaded_at_ts = chrono::Utc::now().timestamp();
        Ok(Self {
            fv_bytes,
            rv_bytes,
            min_date,
            max_date,
            fv_crc32,
            rv_crc32,
            loaded_at_ts,
        })
    }

    pub fn load_from_dir(raw_dir: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let mut fv_bytes = Vec::new();
        File::open(raw_dir.join("fv_free.zip"))?.read_to_end(&mut fv_bytes)?;
        let mut rv_bytes = Vec::new();
        File::open(raw_dir.join("rv_free.zip"))?.read_to_end(&mut rv_bytes)?;
        Self::from_bytes(fv_bytes, rv_bytes)
    }

    pub fn validate_date(&self, date: NaiveDate) -> Result<(), String> {
        match (self.min_date, self.max_date) {
            (Some(min), Some(max)) => {
                if date < min || date > max {
                    Err(format!(
                        "Requested date {} is outside loaded GTFS schedule bounds ({} to {})",
                        date, min, max
                    ))
                } else {
                    Ok(())
                }
            }
            _ => Err("Loaded GTFS feeds have no calendar service dates".to_string()),
        }
    }
}

pub fn parse_gtfs_time_min(s: &str) -> Option<i32> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let mut parts = s.split(':');
    let h: i32 = parts.next()?.parse().ok()?;
    let m: i32 = parts.next()?.parse().ok()?;
    let sec: i32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0);
    Some(h * 60 + m + if sec >= 30 { 1 } else { 0 })
}

pub fn classify_route(feed: &str, route_short: &str) -> (String, String, bool) {
    let trimmed = route_short.trim();
    let upper = trimmed.to_uppercase();
    let line_clean: String = upper.chars().filter(|c| !c.is_whitespace()).collect();

    let cat = if upper.starts_with("ICE")
        || upper.starts_with("ECE")
        || upper.starts_with("TGV")
        || upper.starts_with("RJ")
        || upper.starts_with("ES")
    {
        "ICE"
    } else if upper.starts_with("IC")
        || upper.starts_with("EC")
        || upper.starts_with("FLX")
        || upper.starts_with("NJ")
        || upper.starts_with("EN")
        || upper.starts_with("BTE")
    {
        "IC"
    } else if upper.starts_with("RE")
        || upper.starts_with("IRE")
        || upper.starts_with("MEX")
        || upper.starts_with("FEX")
        || upper.starts_with("RRX")
    {
        "RE"
    } else if upper.starts_with('S') && upper.chars().nth(1).is_some_and(|c| c.is_ascii_digit() || c == ' ') {
        "S"
    } else if upper.starts_with("RB") {
        "RB"
    } else if feed == "fv" {
        "IC"
    } else {
        "RB"
    };

    let is_ld = cat == "ICE" || cat == "IC" || (feed == "fv" && cat != "RE" && cat != "RB" && cat != "S");
    (cat.to_string(), line_clean, is_ld)
}

fn active_services_for_date(
    zip: &mut ZipArchive<std::io::Cursor<&[u8]>>,
    date: NaiveDate,
) -> Result<HashSet<String>, Box<dyn std::error::Error>> {
    let date_int = date.year() * 10000 + date.month() as i32 * 100 + date.day() as i32;
    let wd_idx = date.weekday().num_days_from_monday() as usize;
    let mut active = HashSet::new();

    if let Ok(file) = zip.by_name("calendar.txt") {
        let mut rdr = csv::Reader::from_reader(BufReader::new(file));
        let headers = rdr.headers()?.clone();
        let idx = |name: &str| headers.iter().position(|h| h == name);
        let i_sid = idx("service_id").unwrap_or(0);
        let day_names = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];
        let i_days: Vec<Option<usize>> = day_names.iter().map(|d| idx(d)).collect();
        let i_start = idx("start_date");
        let i_end = idx("end_date");

        for rec in rdr.records() {
            let rec = rec?;
            let sid = rec.get(i_sid).unwrap_or("").trim();
            if sid.is_empty() {
                continue;
            }
            let start = i_start.and_then(|i| rec.get(i)?.parse::<i32>().ok()).unwrap_or(0);
            let end = i_end.and_then(|i| rec.get(i)?.parse::<i32>().ok()).unwrap_or(99999999);
            let day_on = i_days[wd_idx]
                .and_then(|i| rec.get(i))
                .is_some_and(|v| v.trim() == "1");
            if day_on && date_int >= start && date_int <= end {
                active.insert(sid.to_string());
            }
        }
    }

    if let Ok(file) = zip.by_name("calendar_dates.txt") {
        let mut rdr = csv::Reader::from_reader(BufReader::new(file));
        let headers = rdr.headers()?.clone();
        let idx = |name: &str| headers.iter().position(|h| h == name);
        let i_sid = idx("service_id").unwrap_or(0);
        let i_exc = idx("exception_type").unwrap_or(1);
        let i_date = idx("date").unwrap_or(2);
        for rec in rdr.records() {
            let rec = rec?;
            let d = rec.get(i_date).and_then(|x| x.trim().parse::<i32>().ok()).unwrap_or(0);
            if d != date_int {
                continue;
            }
            let sid = rec.get(i_sid).unwrap_or("").trim();
            let exc = rec.get(i_exc).unwrap_or("").trim();
            if exc == "1" {
                active.insert(sid.to_string());
            } else if exc == "2" {
                active.remove(sid);
            }
        }
    }

    Ok(active)
}

pub fn haversine_m(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let r = 6371000.0;
    let p1 = lat1.to_radians();
    let p2 = lat2.to_radians();
    let dp = (lat2 - lat1).to_radians();
    let dl = (lon2 - lon1).to_radians();
    let a = (dp / 2.0).sin().powi(2) + p1.cos() * p2.cos() * (dl / 2.0).sin().powi(2);
    2.0 * r * a.sqrt().min(1.0).asin()
}

fn contains_word(haystack: &str, word: &str) -> bool {
    let bytes = haystack.as_bytes();
    let wlen = word.len();
    let mut i = 0;
    while i + wlen <= bytes.len() {
        if haystack[i..].starts_with(word) {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let after = i + wlen;
            let next_ok = after == bytes.len() || !bytes[after].is_ascii_alphanumeric();
            if prev_ok && next_ok {
                return true;
            }
        }
        let ch = haystack[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }
    false
}

fn replace_word_local(s: &str, from: &str, to: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if s[i..].starts_with(from) {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let after = i + from.len();
            let next_ok = after == bytes.len() || !bytes[after].is_ascii_alphanumeric();
            if prev_ok && next_ok {
                out.push_str(to);
                i = after;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Extract multi-track wing range (`Gl.5-10`, `Gl.27-36`, `Gl.11-12`) or `(tief)` from a child stop name.
fn extract_child_zone(child_name: &str) -> Option<String> {
    let low = child_name.to_lowercase();
    if low.contains("(tief)") || contains_word(&low, "tief") {
        return Some("tief".to_string());
    }
    // Look for "gl." followed by "<digits>-<digits>" (wing ranges, NOT single tracks like "Gl. 12")
    let bytes = low.as_bytes();
    let mut i = 0;
    while i + 3 <= bytes.len() {
        if low[i..].starts_with("gl.") {
            let mut j = i + 3;
            while j < bytes.len() && bytes[j] == b' ' {
                j += 1;
            }
            let d1_start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            let d1_end = j;
            if d1_end > d1_start {
                while j < bytes.len() && bytes[j] == b' ' {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'-' {
                    j += 1;
                    while j < bytes.len() && bytes[j] == b' ' {
                        j += 1;
                    }
                    let d2_start = j;
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    if j > d2_start {
                        let a = &low[d1_start..d1_end];
                        let b = &low[d2_start..j];
                        return Some(format!("Gl.{a}-{b}"));
                    }
                }
            }
        }
        let ch = low[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }
    None
}

/// Identify functional sub-hub zone tokens on separate-parent stops (Pattern A).
fn extract_parent_subhub_zone(raw_name: &str, child_names: &[&str]) -> Option<String> {
    let low = raw_name.to_lowercase();
    if low.contains("(tief)") || contains_word(&low, "tief") {
        return Some("tief".to_string());
    }
    if !child_names.is_empty()
        && child_names.iter().all(|cn| {
            let cl = cn.to_lowercase();
            cl.contains("(tief)") || contains_word(&cl, "tief")
        })
    {
        return Some("tief".to_string());
    }
    if low.contains("kirchenallee") || low.contains("(s-bahn)") || contains_word(&low, "s-bahn") {
        return Some("S-Bahn".to_string());
    }
    if low.contains("vorplatz") || low.contains("willy-brandt-pl") {
        return Some("Vorplatz".to_string());
    }
    if low.contains("albtalbahnhof") {
        return Some("Albtalbahnhof".to_string());
    }
    if low.contains("(u, tram)") {
        return Some("U/Tram".to_string());
    }
    if low.contains("(hsb)") {
        return Some("HSB".to_string());
    }
    if low.contains("sonderbstg") {
        return Some("Sonderbstg".to_string());
    }
    if low.contains("(bus)") {
        return Some("Bus".to_string());
    }
    None
}

/// Functional-token-preserving identity key used to decide whether two co-located parents
/// sharing a `station_key` are true FV/RV duplicates (e.g. `Bremen Hauptbahnhof` / `Bremen Hbf`,
/// `Leipzig Hbf` / `Leipzig Central Station (FlixTrain)`, single-track `Gl. 1`) vs. distinct
/// sub-hubs or street stops.
fn identity_norm(raw_name: &str) -> String {
    let mut s = raw_name.trim().to_lowercase();
    s = s.replace("(flixtrain)", " ");
    s = s.replace("central station", "hbf");
    s = s.replace("(haltepunkt)", " ");

    // Strip single-track suffixes like "gl. 1", "gl. 3a", "gl. 44" (NOT range "gl. 5-10")
    let mut stripped = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if prev_ok && s[i..].starts_with("gl.") {
            let mut j = i + 3;
            while j < bytes.len() && bytes[j] == b' ' {
                j += 1;
            }
            let d_start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > d_start {
                if j < bytes.len() && bytes[j].is_ascii_lowercase() {
                    j += 1;
                }
                let mut k = j;
                while k < bytes.len() && bytes[k] == b' ' {
                    k += 1;
                }
                let is_range = k < bytes.len() && bytes[k] == b'-';
                let next_ok = j == bytes.len() || !bytes[j].is_ascii_alphanumeric();
                if !is_range && next_ok {
                    stripped.push(' ');
                    i = j;
                    continue;
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        stripped.push(ch);
        i += ch.len_utf8();
    }

    let mut owned = replace_word_local(&stripped, "hauptbahnhof", "hbf");
    owned = replace_word_local(&owned, "bahnhof", "");
    owned = replace_word_local(&owned, "bhf", "");
    owned = replace_word_local(&owned, "bf", "");
    owned = owned
        .replace('ß', "ss")
        .replace('ä', "ae")
        .replace('ö', "oe")
        .replace('ü', "ue");

    let ascii: String = owned
        .nfkd()
        .filter(|c| c.is_ascii())
        .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
        .collect();
    let mut parts: Vec<&str> = ascii.split_whitespace().collect();
    if parts.len() >= 2 && parts[0] == parts[1] {
        parts.remove(0);
    }
    parts.join(" ")
}

fn is_level_zone(z: Option<&str>) -> bool {
    matches!(z, Some("tief" | "S-Bahn" | "Gl.11-12" | "U/Tram"))
}

fn format_station_display(hub_name: &str, zone: Option<&str>) -> String {
    match zone {
        Some(z) if !z.is_empty() && z != "main" => {
            if hub_name.to_lowercase().contains(&z.to_lowercase()) {
                hub_name.to_string()
            } else {
                format!("{hub_name} ({z})")
            }
        }
        _ => hub_name.to_string(),
    }
}

pub fn build_day_timetable(
    feeds: &StaticFeeds,
    model: &DelayModel,
    date: NaiveDate,
) -> Result<DayTimetable, Box<dyn std::error::Error>> {
    let transfer_cfg = TransferTimesConfig::load_default();
    build_day_timetable_with_transfers(feeds, model, &transfer_cfg, date)
}

pub fn build_day_timetable_with_transfers(
    feeds: &StaticFeeds,
    model: &DelayModel,
    transfer_cfg: &TransferTimesConfig,
    date: NaiveDate,
) -> Result<DayTimetable, Box<dyn std::error::Error>> {
    let next_date = date + Duration::days(1);
    let is_weekend = date.weekday().num_days_from_monday() >= 5;
    let next_is_weekend = next_date.weekday().num_days_from_monday() >= 5;

    // Pass 1: Read stops.txt across both FV and RV feeds so parent/child zone analysis sees the full hub.
    struct RawParent {
        sid: String,
        name: String,
        lat: f64,
        lon: f64,
        in_fv: bool,
    }
    struct RawChild {
        name: String,
        parent: String,
        lat: f64,
        lon: f64,
    }
    let mut parent_map: HashMap<String, RawParent> = HashMap::new();
    let mut child_map: HashMap<String, RawChild> = HashMap::new();
    let mut children_by_parent: HashMap<String, Vec<String>> = HashMap::new();

    for (feed_tag, bytes) in [("fv", feeds.fv_bytes.as_slice()), ("rv", feeds.rv_bytes.as_slice())] {
        let mut zip = ZipArchive::new(std::io::Cursor::new(bytes))?;
        let file = zip.by_name("stops.txt")?;
        let mut rdr = csv::Reader::from_reader(BufReader::new(file));
        let headers = rdr.headers()?.clone();
        let idx = |name: &str| headers.iter().position(|h| h == name);
        let i_id = idx("stop_id").unwrap();
        let i_name = idx("stop_name").unwrap();
        let i_parent = idx("parent_station");
        let i_lat = idx("stop_lat");
        let i_lon = idx("stop_lon");
        let i_lt = idx("location_type");

        for rec in rdr.records() {
            let rec = rec?;
            let sid = rec.get(i_id).unwrap_or("").trim().to_string();
            let sname = rec.get(i_name).unwrap_or("").trim().to_string();
            let parent = i_parent.and_then(|i| rec.get(i)).unwrap_or("").trim().to_string();
            let lat = i_lat.and_then(|i| rec.get(i)?.parse::<f64>().ok()).unwrap_or(0.0);
            let lon = i_lon.and_then(|i| rec.get(i)?.parse::<f64>().ok()).unwrap_or(0.0);
            let lt = i_lt.and_then(|i| rec.get(i)).unwrap_or("").trim().to_string();

            if lt == "1" || parent.is_empty() {
                parent_map
                    .entry(sid.clone())
                    .and_modify(|p| {
                        if feed_tag == "fv" && !p.in_fv {
                            p.in_fv = true;
                        }
                    })
                    .or_insert(RawParent {
                        sid,
                        name: sname,
                        lat,
                        lon,
                        in_fv: feed_tag == "fv",
                    });
            } else {
                if !child_map.contains_key(&sid) {
                    children_by_parent
                        .entry(parent.clone())
                        .or_default()
                        .push(sid.clone());
                    child_map.insert(
                        sid,
                        RawChild {
                            name: sname,
                            parent,
                            lat,
                            lon,
                        },
                    );
                }
            }
        }
    }

    // Order parents deterministically so main rail halls register before FlixTrain/sub-hub/single-track
    // and before spatially-matched nearby stops (e.g. D-Wehrhahn S before D-Zoo S).
    let name_matches_key = |p: &RawParent| -> u8 {
        let Some(sk) = model.resolve_station_key(&p.sid, &p.name) else {
            return 0;
        };
        let p_norm = norm_station(&p.name);
        if p_norm == sk {
            return 3;
        }
        let canon = model.canonical_display_name(&p.sid, &p.name);
        if identity_norm(&p.name) == identity_norm(&canon) {
            return 2;
        }
        // Check if the distinctive tail token(s) of sk appear in p_norm (e.g. "wehrhahn" in "d wehrhahn s")
        let sk_tokens: Vec<&str> = sk.split_whitespace().collect();
        if let Some(last_tok) = sk_tokens.last() {
            if last_tok.len() >= 3 && p_norm.contains(last_tok) {
                return 1;
            }
        }
        0
    };
    let mut parent_sids: Vec<String> = parent_map.keys().cloned().collect();
    parent_sids.sort_by(|a, b| {
        let pa = &parent_map[a];
        let pb = &parent_map[b];
        let a_kids: Vec<&str> = children_by_parent
            .get(a)
            .map(|v| v.iter().filter_map(|c| child_map.get(c).map(|r| r.name.as_str())).collect())
            .unwrap_or_default();
        let b_kids: Vec<&str> = children_by_parent
            .get(b)
            .map(|v| v.iter().filter_map(|c| child_map.get(c).map(|r| r.name.as_str())).collect())
            .unwrap_or_default();
        let a_sub = extract_parent_subhub_zone(&pa.name, &a_kids).is_some();
        let b_sub = extract_parent_subhub_zone(&pb.name, &b_kids).is_some();
        let a_flx = pa.name.to_lowercase().contains("flixtrain");
        let b_flx = pb.name.to_lowercase().contains("flixtrain");
        let a_km = name_matches_key(pa);
        let b_km = name_matches_key(pb);

        a_sub
            .cmp(&b_sub)
            .then_with(|| pb.in_fv.cmp(&pa.in_fv))
            .then_with(|| a_flx.cmp(&b_flx))
            .then_with(|| b_km.cmp(&a_km))
            .then_with(|| b_kids.len().cmp(&a_kids.len()))
            .then_with(|| a.cmp(b))
    });

    let mut stations: Vec<Station> = Vec::new();
    let mut hubs: Vec<Hub> = Vec::new();
    let mut gtfs_id_to_station: HashMap<String, u32> = HashMap::new();
    let mut key_to_stations: HashMap<String, Vec<u32>> = HashMap::new();
    let mut primary_hub_for_key: HashMap<String, u32> = HashMap::new();
    let mut stop_raw_coords: HashMap<String, (f64, f64)> = HashMap::new();

    for (sid, p) in &parent_map {
        stop_raw_coords.insert(sid.clone(), (p.lat, p.lon));
    }
    for (sid, c) in &child_map {
        stop_raw_coords.insert(sid.clone(), (c.lat, c.lon));
    }

    let make_station_entry = |st_idx: u32,
                              gtfs_id: String,
                              hub_id: u32,
                              hub_name: String,
                              zone_label: Option<String>,
                              raw_name: String,
                              station_key: Option<String>,
                              lat: f64,
                              lon: f64,
                              model: &DelayModel|
     -> Station {
        let display_name = format_station_display(&hub_name, zone_label.as_deref());
        let norm_name = norm_station(&display_name);
        let rho = model.station_rho(station_key.as_deref());
        let bn = model.bottleneck(station_key.as_deref());
        Station {
            idx: st_idx,
            gtfs_id,
            name: display_name,
            raw_name,
            norm_name,
            station_key,
            hub_id,
            hub_name,
            zone_label,
            lat,
            lon,
            daily_departures: 0,
            min_transfer_min: 4,
            floor_transfer_min: 2,
            rho,
            avg_added_delay: bn.map(|b| b.avg_added_delay).unwrap_or(0.0),
            avg_delay: bn.map(|b| b.avg_delay).unwrap_or(0.0),
            p_gt5: bn.map(|b| b.p_gt5).unwrap_or(0.0),
            cancel_rate: bn.map(|b| b.cancel_rate).unwrap_or(0.0),
        }
    };

    // Pass 2: Register stations with Pattern A (separate-parent sub-hubs + functional-token guard)
    // and Pattern B (single-parent child-name zones: Berlin oben/tief, München Gl.5-10/Gl.27-36, Köln Messe/Deutz Gl.11-12).
    for sid in &parent_sids {
        let p = &parent_map[sid];
        let sk = model.resolve_station_key(&p.sid, &p.name).map(|s| s.to_string());
        let kid_sids: Vec<String> = children_by_parent.get(sid).cloned().unwrap_or_default();
        let kid_names: Vec<&str> = kid_sids
            .iter()
            .filter_map(|cs| child_map.get(cs).map(|r| r.name.as_str()))
            .collect();

        // Check Pattern B: single parent with children in multiple distinct structural zones
        let mut zone_children: HashMap<Option<String>, Vec<String>> = HashMap::new();
        for csid in &kid_sids {
            if let Some(cr) = child_map.get(csid) {
                let z = extract_child_zone(&cr.name);
                zone_children.entry(z).or_default().push(csid.clone());
            }
        }
        let has_none_zone = zone_children.contains_key(&None);
        let mut named_zones: Vec<String> = zone_children
            .keys()
            .filter_map(|k| k.clone())
            .collect();
        named_zones.sort();

        if has_none_zone && !named_zones.is_empty() {
            // Pattern B split! All zones belong to a single Hub.
            let hub_name = model.canonical_display_name(&p.sid, &p.name);
            let hub_id = hubs.len() as u32;
            let primary_zone = if named_zones.len() == 1 && named_zones[0] == "tief" {
                Some("oben".to_string())
            } else {
                None
            };

            let primary_idx = stations.len() as u32;
            let primary_st = make_station_entry(
                primary_idx,
                p.sid.clone(),
                hub_id,
                hub_name.clone(),
                primary_zone,
                p.name.clone(),
                sk.clone(),
                p.lat,
                p.lon,
                model,
            );
            stations.push(primary_st);
            gtfs_id_to_station.insert(p.sid.clone(), primary_idx);
            if let Some(ref k) = sk {
                key_to_stations.entry(k.clone()).or_default().push(primary_idx);
            }
            if let Some(main_kids) = zone_children.get(&None) {
                for csid in main_kids {
                    gtfs_id_to_station.insert(csid.clone(), primary_idx);
                }
            }

            let mut members = vec![primary_idx];
            for z in named_zones {
                let z_kids = zone_children.get(&Some(z.clone())).cloned().unwrap_or_default();
                let (mut sum_lat, mut sum_lon, mut cnt) = (0.0, 0.0, 0usize);
                for csid in &z_kids {
                    if let Some(cr) = child_map.get(csid) {
                        if cr.lat != 0.0 || cr.lon != 0.0 {
                            sum_lat += cr.lat;
                            sum_lon += cr.lon;
                            cnt += 1;
                        }
                    }
                }
                let (z_lat, z_lon) = if cnt > 0 {
                    (sum_lat / cnt as f64, sum_lon / cnt as f64)
                } else {
                    (p.lat, p.lon)
                };
                let z_idx = stations.len() as u32;
                let z_gtfs_id = format!("{}::{}", p.sid, z);
                let z_st = make_station_entry(
                    z_idx,
                    z_gtfs_id.clone(),
                    hub_id,
                    hub_name.clone(),
                    Some(z.clone()),
                    format!("{} ({})", p.name, z),
                    sk.clone(),
                    z_lat,
                    z_lon,
                    model,
                );
                stations.push(z_st);
                gtfs_id_to_station.insert(z_gtfs_id, z_idx);
                for csid in z_kids {
                    gtfs_id_to_station.insert(csid, z_idx);
                }
                if let Some(ref k) = sk {
                    key_to_stations.entry(k.clone()).or_default().push(z_idx);
                }
                members.push(z_idx);
            }

            hubs.push(Hub {
                id: hub_id,
                primary_gtfs_id: p.sid.clone(),
                norm_name: norm_station(&hub_name),
                name: hub_name,
                station_key: sk.clone(),
                member_stations: members,
                daily_departures: 0,
                avg_added_delay: stations[primary_idx as usize].avg_added_delay,
                avg_delay: stations[primary_idx as usize].avg_delay,
            });
            if let Some(ref k) = sk {
                primary_hub_for_key.entry(k.clone()).or_insert(hub_id);
            }
            continue;
        }

        // Pattern A / normal parent station
        let pzone = extract_parent_subhub_zone(&p.name, &kid_names);
        let p_id_norm = identity_norm(&p.name);

        // Functional-token guard: merge co-located same-key parents ONLY when same functional zone AND matching identity_norm.
        let merged_idx = sk.as_ref().and_then(|k| {
            key_to_stations.get(k).and_then(|cands| {
                cands.iter().copied().find(|&cidx| {
                    let cst = &stations[cidx as usize];
                    if haversine_m(p.lat, p.lon, cst.lat, cst.lon) >= 450.0 {
                        return false;
                    }
                    if cst.zone_label != pzone {
                        return false;
                    }
                    identity_norm(&cst.raw_name) == p_id_norm
                })
            })
        });

        if let Some(existing_idx) = merged_idx {
            gtfs_id_to_station.insert(p.sid.clone(), existing_idx);
            for csid in &kid_sids {
                gtfs_id_to_station.insert(csid.clone(), existing_idx);
            }
            continue;
        }

        // Check whether this is a Pattern A sub-hub belonging to an existing co-located Hub (<450m, same station_key)
        let existing_hub_id = if pzone.is_some() {
            sk.as_ref().and_then(|k| {
                key_to_stations.get(k).and_then(|cands| {
                    cands.iter().copied().find_map(|cidx| {
                        let cst = &stations[cidx as usize];
                        if haversine_m(p.lat, p.lon, cst.lat, cst.lon) < 450.0 {
                            Some(cst.hub_id)
                        } else {
                            None
                        }
                    })
                })
            })
        } else {
            None
        };

        // Guard against nearby street/tram/S-Bahn stops (within ~1km) that spatially inherited a nearby
        // DB station's `station_key` in `delay_model.json`: if another primary hub already claimed this
        // `station_key` and this stop neither merged nor joined as a Pattern A sub-hub, keep its own
        // `p.name` as a standalone Hub rather than creating duplicate "Karlsruhe Hbf" / "Düsseldorf Wehrhahn" entries!
        let has_claimed_same_key = pzone.is_none()
            && sk.as_ref().is_some_and(|k| primary_hub_for_key.contains_key(k));

        let st_idx = stations.len() as u32;
        let (hub_id, hub_name) = if let Some(hid) = existing_hub_id {
            let hname = hubs[hid as usize].name.clone();
            hubs[hid as usize].member_stations.push(st_idx);
            (hid, hname)
        } else {
            let hid = hubs.len() as u32;
            let hname = if has_claimed_same_key {
                p.name.clone()
            } else {
                model.canonical_display_name(&p.sid, &p.name)
            };
            let bn = model.bottleneck(sk.as_deref());
            hubs.push(Hub {
                id: hid,
                primary_gtfs_id: p.sid.clone(),
                norm_name: norm_station(&hname),
                name: hname.clone(),
                station_key: sk.clone(),
                member_stations: vec![st_idx],
                daily_departures: 0,
                avg_added_delay: bn.map(|b| b.avg_added_delay).unwrap_or(0.0),
                avg_delay: bn.map(|b| b.avg_delay).unwrap_or(0.0),
            });
            if let Some(ref k) = sk {
                primary_hub_for_key.entry(k.clone()).or_insert(hid);
            }
            (hid, hname)
        };

        let st = make_station_entry(
            st_idx,
            p.sid.clone(),
            hub_id,
            hub_name,
            pzone,
            p.name.clone(),
            sk.clone(),
            p.lat,
            p.lon,
            model,
        );
        stations.push(st);
        gtfs_id_to_station.insert(p.sid.clone(), st_idx);
        for csid in &kid_sids {
            gtfs_id_to_station.insert(csid.clone(), st_idx);
        }
        if let Some(ref k) = sk {
            key_to_stations.entry(k.clone()).or_default().push(st_idx);
        }
    }

    // Ensure any orphan child stops whose parent appeared only in one feed still resolve cleanly
    for (csid, cr) in &child_map {
        if !gtfs_id_to_station.contains_key(csid) {
            if let Some(&st_idx) = gtfs_id_to_station.get(&cr.parent) {
                gtfs_id_to_station.insert(csid.clone(), st_idx);
            }
        }
    }

    // Pass 3: Parse routes, calendars, trips, and stop_times for both feeds
    let mut trips: Vec<Trip> = Vec::new();
    let mut raw_trip_to_indices: HashMap<String, Vec<u32>> = HashMap::new();

    for (feed_tag, bytes) in [("fv", feeds.fv_bytes.as_slice()), ("rv", feeds.rv_bytes.as_slice())] {
        let mut zip = ZipArchive::new(std::io::Cursor::new(bytes))?;

        let mut route_info: HashMap<String, (String, String, String, bool)> = HashMap::new();
        {
            let file = zip.by_name("routes.txt")?;
            let mut rdr = csv::Reader::from_reader(BufReader::new(file));
            let headers = rdr.headers()?.clone();
            let idx = |name: &str| headers.iter().position(|h| h == name);
            let i_rid = idx("route_id").unwrap();
            let i_short = idx("route_short_name");
            let i_long = idx("route_long_name");
            for rec in rdr.records() {
                let rec = rec?;
                let rid = rec.get(i_rid).unwrap_or("").trim().to_string();
                let mut rshort = i_short.and_then(|i| rec.get(i)).unwrap_or("").trim().to_string();
                if rshort.is_empty() {
                    rshort = i_long.and_then(|i| rec.get(i)).unwrap_or("").trim().to_string();
                }
                let (cat, line_clean, is_ld) = classify_route(feed_tag, &rshort);
                route_info.insert(rid, (rshort, cat, line_clean, is_ld));
            }
        }

        let active_today = active_services_for_date(&mut zip, date)?;
        let active_next = active_services_for_date(&mut zip, next_date)?;

        struct TripMeta {
            route_short: String,
            train_cat: String,
            line_clean: String,
            is_ld: bool,
            run_today: bool,
            run_next: bool,
        }
        let mut active_trips_meta: HashMap<String, TripMeta> = HashMap::new();
        {
            let file = zip.by_name("trips.txt")?;
            let mut rdr = csv::Reader::from_reader(BufReader::new(file));
            let headers = rdr.headers()?.clone();
            let idx = |name: &str| headers.iter().position(|h| h == name);
            let i_rid = idx("route_id").unwrap();
            let i_sid = idx("service_id").unwrap();
            let i_tid = idx("trip_id").unwrap();

            for rec in rdr.records() {
                let rec = rec?;
                let sid = rec.get(i_sid).unwrap_or("").trim();
                let run_today = active_today.contains(sid);
                let run_next = active_next.contains(sid);
                if !run_today && !run_next {
                    continue;
                }
                let rid = rec.get(i_rid).unwrap_or("").trim();
                let tid = rec.get(i_tid).unwrap_or("").trim().to_string();
                if let Some((rshort, cat, line_clean, is_ld)) = route_info.get(rid) {
                    active_trips_meta.insert(
                        tid,
                        TripMeta {
                            route_short: rshort.clone(),
                            train_cat: cat.clone(),
                            line_clean: line_clean.clone(),
                            is_ld: *is_ld,
                            run_today,
                            run_next,
                        },
                    );
                }
            }
        }

        struct StopTimeRow {
            seq: u32,
            station_idx: u32,
            child_id: String,
            coord: (f64, f64),
            arr_min: i32,
            dep_min: i32,
        }
        let mut trip_stops: HashMap<String, Vec<StopTimeRow>> = HashMap::new();
        {
            let file = zip.by_name("stop_times.txt")?;
            let mut rdr = csv::Reader::from_reader(BufReader::new(file));
            let headers = rdr.headers()?.clone();
            let idx = |name: &str| headers.iter().position(|h| h == name);
            let i_tid = idx("trip_id").unwrap();
            let i_arr = idx("arrival_time").unwrap();
            let i_dep = idx("departure_time").unwrap();
            let i_sid = idx("stop_id").unwrap();
            let i_seq = idx("stop_sequence").unwrap();

            for rec in rdr.records() {
                let rec = rec?;
                let tid = rec.get(i_tid).unwrap_or("").trim();
                if !active_trips_meta.contains_key(tid) {
                    continue;
                }
                let sid = rec.get(i_sid).unwrap_or("").trim();
                let Some(&st_idx) = gtfs_id_to_station.get(sid) else {
                    continue;
                };
                let coord = stop_raw_coords
                    .get(sid)
                    .copied()
                    .unwrap_or_else(|| {
                        let st = &stations[st_idx as usize];
                        (st.lat, st.lon)
                    });
                let arr_m = parse_gtfs_time_min(rec.get(i_arr).unwrap_or(""));
                let dep_m = parse_gtfs_time_min(rec.get(i_dep).unwrap_or(""));
                let (arr_min, dep_min) = match (arr_m, dep_m) {
                    (Some(a), Some(d)) => (a, d.max(a)),
                    (Some(a), None) => (a, a),
                    (None, Some(d)) => (d, d),
                    (None, None) => continue,
                };
                let seq: u32 = rec.get(i_seq).and_then(|x| x.trim().parse().ok()).unwrap_or(0);
                trip_stops
                    .entry(tid.to_string())
                    .or_default()
                    .push(StopTimeRow {
                        seq,
                        station_idx: st_idx,
                        child_id: sid.to_string(),
                        coord,
                        arr_min,
                        dep_min,
                    });
            }
        }

        let mut trip_ids: Vec<String> = trip_stops.keys().cloned().collect();
        trip_ids.sort();
        for tid in trip_ids {
            let mut rows = trip_stops.remove(&tid).unwrap();
            if rows.len() < 2 {
                continue;
            }
            rows.sort_unstable_by(|a, b| {
                a.seq
                    .cmp(&b.seq)
                    .then_with(|| a.arr_min.cmp(&b.arr_min))
                    .then_with(|| a.dep_min.cmp(&b.dep_min))
                    .then_with(|| a.station_idx.cmp(&b.station_idx))
            });
            let meta = &active_trips_meta[&tid];

            for (day_offset, weekend_flag, max_first_dep) in [
                (0i32, is_weekend, 2000i32),
                (1440i32, next_is_weekend, 300i32),
            ] {
                let active_flag = if day_offset == 0 { meta.run_today } else { meta.run_next };
                if !active_flag {
                    continue;
                }
                if rows[0].dep_min > max_first_dep {
                    continue;
                }

                let mut stop_indices = Vec::with_capacity(rows.len());
                let mut stop_coords = Vec::with_capacity(rows.len());
                let mut stop_child_ids = Vec::with_capacity(rows.len());
                let mut arr_mins: Vec<i32> = Vec::with_capacity(rows.len());
                let mut dep_mins: Vec<i32> = Vec::with_capacity(rows.len());
                let mut dists = Vec::with_capacity(rows.len());

                for r in &rows {
                    let am = r.arr_min + day_offset;
                    let dm = r.dep_min + day_offset;
                    if day_offset > 0 && am > 1800 {
                        break;
                    }
                    // Eliminate consecutive self-loop stops cleanly
                    if stop_indices.last() == Some(&r.station_idx) {
                        if let Some(last_dep) = dep_mins.last_mut() {
                            *last_dep = (*last_dep).max(dm);
                        }
                        continue;
                    }
                    let pos = stop_indices.len();
                    stop_indices.push(r.station_idx);
                    stop_coords.push(r.coord);
                    stop_child_ids.push(r.child_id.clone());
                    arr_mins.push(am);
                    dep_mins.push(dm);
                    let st = &stations[r.station_idx as usize];
                    let dist = model.predict(
                        st.station_key.as_deref(),
                        &meta.train_cat,
                        am,
                        weekend_flag,
                        pos as u16,
                        &meta.line_clean,
                    );
                    dists.push(dist);
                }
                if stop_indices.len() < 2 {
                    continue;
                }
                if day_offset == 0 {
                    for &sidx in &stop_indices[..stop_indices.len() - 1] {
                        stations[sidx as usize].daily_departures += 1;
                    }
                }
                let next_corridor_dep_gap_mins = vec![u16::MAX; stop_indices.len()];
                let trip_idx = trips.len() as u32;
                let suffix = if day_offset == 0 { "" } else { "+1" };
                let internal_id = format!("{feed_tag}:{tid}{suffix}");
                raw_trip_to_indices.entry(tid.clone()).or_default().push(trip_idx);
                trips.push(Trip {
                    idx: trip_idx,
                    internal_id,
                    raw_trip_id: tid.clone(),
                    feed: feed_tag,
                    route_short: meta.route_short.clone(),
                    train_cat: meta.train_cat.clone(),
                    line_clean: meta.line_clean.clone(),
                    is_long_distance: meta.is_ld,
                    service_day_offset: day_offset,
                    stop_indices,
                    stop_coords,
                    stop_child_ids,
                    arr_mins,
                    dep_mins,
                    next_corridor_dep_gap_mins,
                    dists,
                });
            }
        }
    }

    // Pass 4: Set curated + parametric same-zone minimum transfer times & physical sprint floors
    for st in &mut stations {
        let is_primary_key_hub = st
            .station_key
            .as_deref()
            .and_then(|k| primary_hub_for_key.get(k))
            .is_some_and(|&hid| hid == st.hub_id);
        let curated_same = if is_primary_key_hub {
            transfer_cfg.same_zone_transfer(st.station_key.as_deref(), st.zone_label.as_deref())
        } else {
            None
        };
        if let Some((w, f)) = curated_same {
            st.min_transfer_min = w;
            st.floor_transfer_min = f;
        } else if st.zone_label.is_some() {
            // Compact sub-hub (e.g. 2-track underground S-Bahn or Vorplatz stop)
            st.min_transfer_min = 3;
            st.floor_transfer_min = 2;
        } else {
            let is_hbf = st.norm_name.contains("hbf");
            if is_hbf || st.daily_departures >= 250 {
                st.min_transfer_min = 6;
                st.floor_transfer_min = 3;
            } else if st.daily_departures >= 80 {
                st.min_transfer_min = 5;
                st.floor_transfer_min = 3;
            } else {
                st.min_transfer_min = 4;
                st.floor_transfer_min = 2;
            }
        }
    }

    // Aggregate daily_departures onto Hubs
    for hub in &mut hubs {
        hub.daily_departures = hub
            .member_stations
            .iter()
            .map(|&idx| stations[idx as usize].daily_departures)
            .sum();
    }

    // Pass 5: Build intra-hub footpaths (Patterns A & B) and cross-key twin footpaths (Pattern C)
    let mut footpaths: Vec<Vec<Footpath>> = vec![Vec::new(); stations.len()];
    for hub in &hubs {
        if hub.member_stations.len() < 2 {
            continue;
        }
        for &u in &hub.member_stations {
            for &v in &hub.member_stations {
                if u == v {
                    continue;
                }
                let su = &stations[u as usize];
                let sv = &stations[v as usize];
                let zu = su.zone_label.as_deref().unwrap_or("main");
                let zv = sv.zone_label.as_deref().unwrap_or("main");
                let (walk_min, floor_min, is_curated, note) =
                    if let Some((w, f, n)) = transfer_cfg.curated_pair(su.station_key.as_deref(), zu, zv) {
                        (w, f, true, n)
                    } else {
                        let dist = haversine_m(su.lat, su.lon, sv.lat, sv.lon);
                        let level_change = is_level_zone(su.zone_label.as_deref())
                            != is_level_zone(sv.zone_label.as_deref());
                        let (w, f) = transfer_cfg.parametric_walk(dist, level_change);
                        (w, f, false, None)
                    };
                footpaths[u as usize].push(Footpath {
                    to_stop: v,
                    walk_min,
                    floor_min,
                    is_curated,
                    note,
                    from_label: None,
                    to_label: None,
                    hub_label: None,
                });
            }
        }
    }

    // Pattern C: Cross-key twin footpaths (e.g. Frankfurt Flughafen Fernbf <-> Regionalbf)
    for twin in &transfer_cfg.cross_key_twins {
        let find_primary = |key: &str| -> Option<u32> {
            key_to_stations.get(key).and_then(|cands| {
                cands
                    .iter()
                    .copied()
                    .filter(|&idx| stations[idx as usize].zone_label.is_none())
                    .max_by_key(|&idx| {
                        (
                            stations[idx as usize].daily_departures,
                            std::cmp::Reverse(idx),
                        )
                    })
                    .or_else(|| cands.first().copied())
            })
        };
        if let (Some(u), Some(v)) = (find_primary(&twin.key_a), find_primary(&twin.key_b)) {
            if u != v {
                if !footpaths[u as usize].iter().any(|fp| fp.to_stop == v) {
                    footpaths[u as usize].push(Footpath {
                        to_stop: v,
                        walk_min: twin.walk_min,
                        floor_min: twin.floor_min,
                        is_curated: true,
                        note: twin.note.clone(),
                        from_label: twin.label_a.clone(),
                        to_label: twin.label_b.clone(),
                        hub_label: twin.hub_label.clone(),
                    });
                }
                if !footpaths[v as usize].iter().any(|fp| fp.to_stop == u) {
                    footpaths[v as usize].push(Footpath {
                        to_stop: u,
                        walk_min: twin.walk_min,
                        floor_min: twin.floor_min,
                        is_curated: true,
                        note: twin.note.clone(),
                        from_label: twin.label_b.clone(),
                        to_label: twin.label_a.clone(),
                        hub_label: twin.hub_label.clone(),
                    });
                }
            }
        }
    }

    // Build chronological connections array (zero self-loops)
    let mut connections = Vec::with_capacity(trips.len() * 8);
    for t in &trips {
        for leg in 0..(t.stop_indices.len() - 1) {
            let u = t.stop_indices[leg];
            let v = t.stop_indices[leg + 1];
            if u == v {
                continue;
            }
            connections.push(Connection {
                trip_idx: t.idx,
                leg_seq: leg as u16,
                from_stop: u,
                to_stop: v,
                dep_min: t.dep_mins[leg],
                arr_min: t.arr_mins[leg + 1],
                is_long_distance: t.is_long_distance,
            });
        }
    }
    connections.sort_unstable_by_key(|c| (c.dep_min, c.arr_min, c.trip_idx, c.leg_seq));

    let mut tt = DayTimetable {
        date_str: date.format("%Y-%m-%d").to_string(),
        is_weekend,
        stations,
        hubs,
        footpaths,
        gtfs_id_to_station,
        trips,
        raw_trip_to_indices,
        connections,
        static_fwd_all: Vec::new(),
        static_bwd_all: Vec::new(),
        static_fwd_reg: Vec::new(),
        static_bwd_reg: Vec::new(),
        systemanschluss_cfg: SystemanschlussHoldsConfig::load_default(),
        hub_platforms_cfg: HubPlatformsConfig::load_default(),
        kopfbahnhof_keys: load_kopfbahnhof_keys_default(),
    };
    tt.build_static_adjacencies();
    tt.build_corridor_dep_gaps();
    Ok(tt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn make_synthetic_zip(stops_txt: &str, trips_txt: &str, stop_times_txt: &str) -> Vec<u8> {
        let mut buf = std::io::Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut buf);
            let opts = zip::write::SimpleFileOptions::default();
            let files = [
                ("stops.txt", stops_txt),
                (
                    "routes.txt",
                    "route_id,route_short_name,route_type\nR1,RE 1,100\nR2,ICE 2,101\n",
                ),
                (
                    "calendar.txt",
                    "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nSVC1,1,1,1,1,1,1,1,20260101,20271231\n",
                ),
                ("calendar_dates.txt", "service_id,exception_type,date\n"),
                ("trips.txt", trips_txt),
                ("stop_times.txt", stop_times_txt),
            ];
            for (name, content) in files {
                zw.start_file(name, opts).unwrap();
                zw.write_all(content.as_bytes()).unwrap();
            }
            zw.finish().unwrap();
        }
        buf.into_inner()
    }

    #[test]
    fn test_day_timetable_is_deterministic_across_repeated_builds() {
        let stops_txt = concat!(
            "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n",
            "P1,Alpha Hbf,50.000,8.000,1,\n",
            "P1_c1,Alpha Hbf (tief),50.001,8.001,0,P1\n",
            "P1_c2,Alpha Hbf Gl.1,50.000,8.000,0,P1\n",
            "P2,Beta Hbf,50.500,8.500,1,\n",
            "P2_c1,Beta Hbf Gl.1,50.500,8.500,0,P2\n",
            "P3,Gamma,51.000,9.000,1,\n",
        );
        // Deliberately unsorted trip IDs and identical departure/arrival times to stress sort tiebreakers
        let trips_txt = concat!(
            "route_id,service_id,trip_id\n",
            "R1,SVC1,T_Z\n",
            "R2,SVC1,T_A\n",
            "R1,SVC1,T_M\n",
            "R2,SVC1,T_B\n",
        );
        let stop_times_txt = concat!(
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n",
            "T_Z,08:00:00,08:00:00,P1_c2,1\n",
            "T_Z,08:30:00,08:30:00,P2_c1,2\n",
            "T_A,08:00:00,08:00:00,P1_c1,1\n",
            "T_A,08:30:00,08:30:00,P2_c1,2\n",
            "T_A,09:00:00,09:00:00,P3,3\n",
            "T_M,08:00:00,08:00:00,P1_c2,1\n",
            "T_M,08:30:00,08:30:00,P3,2\n",
            "T_B,08:15:00,08:15:00,P1_c1,1\n",
            "T_B,08:45:00,08:45:00,P2_c1,2\n",
        );
        let fv_bytes = make_synthetic_zip(stops_txt, trips_txt, stop_times_txt);
        let rv_bytes = make_synthetic_zip(
            "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n",
            "route_id,service_id,trip_id\n",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n",
        );
        let feeds = StaticFeeds::from_bytes(fv_bytes, rv_bytes).unwrap();
        let model_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("data/processed/delay_model.json");
        let model = DelayModel::load(&model_path).unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 16).unwrap();

        let base = build_day_timetable(&feeds, &model, date).unwrap();
        let base_trip_ids: Vec<&str> = base.trips.iter().map(|t| t.internal_id.as_str()).collect();
        let base_conns: Vec<(u32, u16, u32, u32, i32, i32)> = base
            .connections
            .iter()
            .map(|c| (c.trip_idx, c.leg_seq, c.from_stop, c.to_stop, c.dep_min, c.arr_min))
            .collect();
        let base_stations: Vec<(u32, &str)> = base
            .stations
            .iter()
            .map(|s| (s.idx, s.gtfs_id.as_str()))
            .collect();
        let base_gaps: Vec<&[u16]> = base
            .trips
            .iter()
            .map(|t| t.next_corridor_dep_gap_mins.as_slice())
            .collect();

        // Expected sorted trip order: T_A, T_B, T_M, T_Z
        assert_eq!(base_trip_ids, vec!["fv:T_A", "fv:T_B", "fv:T_M", "fv:T_Z"]);

        for _ in 0..8 {
            let tt = build_day_timetable(&feeds, &model, date).unwrap();
            let trip_ids: Vec<&str> = tt.trips.iter().map(|t| t.internal_id.as_str()).collect();
            let conns: Vec<(u32, u16, u32, u32, i32, i32)> = tt
                .connections
                .iter()
                .map(|c| (c.trip_idx, c.leg_seq, c.from_stop, c.to_stop, c.dep_min, c.arr_min))
                .collect();
            let stations: Vec<(u32, &str)> = tt
                .stations
                .iter()
                .map(|s| (s.idx, s.gtfs_id.as_str()))
                .collect();
            let gaps: Vec<&[u16]> = tt
                .trips
                .iter()
                .map(|t| t.next_corridor_dep_gap_mins.as_slice())
                .collect();
            assert_eq!(trip_ids, base_trip_ids);
            assert_eq!(conns, base_conns);
            assert_eq!(stations, base_stations);
            assert_eq!(gaps, base_gaps);
            assert_eq!(tt.static_fwd_all, base.static_fwd_all);
            assert_eq!(tt.static_bwd_all, base.static_bwd_all);
            assert_eq!(tt.gtfs_id_to_station, base.gtfs_id_to_station);
            assert_eq!(tt.raw_trip_to_indices, base.raw_trip_to_indices);
        }
    }
}
