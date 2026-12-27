//! Normalized hub transfer walk rules (`data/transfer_times.json`) compiled
//! against a [`Timetable`]'s cluster table for zero-allocation O(1) routing
//! and API lookups.

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use rtr_core::{ClusterEpoch, ClusterId, LevelTag, StopId};
use rtr_timetable::{ClusterIdx, StopIdx, Timetable};
use serde::{Deserialize, Serialize};

/// Lightweight calendar date (`YYYY-MM-DD`) avoiding a direct `chrono` runtime
/// dependency in `rtr-routing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ServiceDate {
    pub year: i32,
    pub month: u8,
    pub day: u8,
}

impl ServiceDate {
    /// Constructs a validated calendar date.
    pub fn from_ymd(year: i32, month: u8, day: u8) -> Option<Self> {
        if !(1..=12).contains(&month) {
            return None;
        }
        let max_day = days_in_month(year, month);
        if day < 1 || day > max_day {
            return None;
        }
        Some(Self { year, month, day })
    }

    /// Parses `"YYYY-MM-DD"`.
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        let mut parts = s.split('-');
        let y = parts.next()?.parse::<i32>().ok()?;
        let m = parts.next()?.parse::<u8>().ok()?;
        let d = parts.next()?.parse::<u8>().ok()?;
        if parts.next().is_some() {
            return None;
        }
        Self::from_ymd(y, m, d)
    }

    /// Parses `"YYYY-MM"` (inclusive start = 1st of month; inclusive end = last
    /// day of month) or `"YYYY-MM-DD"`.
    pub fn parse_bound(raw: &str, is_end: bool) -> Option<Self> {
        let s = raw.trim();
        let mut parts = s.split('-');
        let y_str = parts.next()?;
        let m_str = parts.next()?;
        if y_str.len() != 4 || m_str.len() != 2 {
            return None;
        }
        let year = y_str.parse::<i32>().ok()?;
        let month = m_str.parse::<u8>().ok()?;
        if !(1..=12).contains(&month) {
            return None;
        }
        match parts.next() {
            None => {
                let day = if is_end {
                    days_in_month(year, month)
                } else {
                    1
                };
                Self::from_ymd(year, month, day)
            }
            Some(d_str) => {
                if d_str.len() != 2 || parts.next().is_some() {
                    return None;
                }
                let day = d_str.parse::<u8>().ok()?;
                Self::from_ymd(year, month, day)
            }
        }
    }

    /// Parses from any `Display` value that formats as `"YYYY-MM-DD"` (such as
    /// `chrono::NaiveDate`).
    pub fn from_display<D: fmt::Display>(value: &D) -> Option<Self> {
        Self::parse(&value.to_string())
    }

    /// Converts a Unix UTC epoch seconds timestamp to its UTC calendar date.
    pub fn from_epoch_utc(epoch_sec: i64) -> Self {
        let z = epoch_sec.div_euclid(86_400) + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = z - era * 146_097;
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = mp + if mp < 10 { 3 } else { -9 };
        let year = (y + if m <= 2 { 1 } else { 0 }) as i32;
        Self {
            year,
            month: m as u8,
            day: d as u8,
        }
    }
}

impl fmt::Display for ServiceDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

#[inline]
const fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

#[inline]
const fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Inclusive calendar validity window parsed from optional `"YYYY-MM"` / `"YYYY-MM-DD"` bounds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ValidityWindow {
    pub valid_from: Option<ServiceDate>,
    pub valid_until: Option<ServiceDate>,
}

impl ValidityWindow {
    /// Parses and validates `valid_from` / `valid_until` bounds.
    pub fn parse(valid_from: Option<&str>, valid_until: Option<&str>) -> Result<Self, String> {
        let from = match valid_from.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => Some(
                ServiceDate::parse_bound(raw, false)
                    .ok_or_else(|| format!("invalid valid_from date '{raw}'"))?,
            ),
            None => None,
        };
        let until = match valid_until.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => Some(
                ServiceDate::parse_bound(raw, true)
                    .ok_or_else(|| format!("invalid valid_until date '{raw}'"))?,
            ),
            None => None,
        };
        if let (Some(f), Some(u)) = (from, until)
            && f > u
        {
            return Err(format!("valid_from ({f}) exceeds valid_until ({u})"));
        }
        Ok(Self {
            valid_from: from,
            valid_until: until,
        })
    }

    /// Returns `true` when `date` falls within `[valid_from, valid_until]` inclusively.
    #[inline]
    pub fn contains_date(&self, date: ServiceDate) -> bool {
        self.valid_from.is_none_or(|f| date >= f) && self.valid_until.is_none_or(|u| date <= u)
    }

    /// Returns `true` when `date` is `None` (no date restriction) or falls within `[valid_from, valid_until]`.
    #[inline]
    pub fn contains(&self, date: Option<ServiceDate>) -> bool {
        date.is_none_or(|d| self.contains_date(d))
    }
}

/// Directed/undirected zone-pair transfer walk override within a hub.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HubZonePairRule {
    pub from_zone: String,
    pub to_zone: String,
    pub walk_sec: u32,
    pub floor_sec: u32,
    pub valid_from: Option<String>,
    pub valid_until: Option<String>,
}

impl HubZonePairRule {
    /// Returns `true` if this zone-pair rule is active on `service_date`.
    pub fn is_valid_on(&self, service_date: Option<ServiceDate>) -> bool {
        ValidityWindow::parse(self.valid_from.as_deref(), self.valid_until.as_deref())
            .is_ok_and(|w| w.contains(service_date))
    }
}

/// Transfer walk rules for one major station hub.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HubTransferRule {
    pub same_zone_sec: u32,
    pub same_zone_floor_sec: u32,
    /// `zone_lower -> (walk_sec, floor_sec)`.
    pub zone_same_sec: BTreeMap<String, (u32, u32)>,
    pub zone_pairs: Vec<HubZonePairRule>,
    pub ifopt_prefixes: Vec<String>,
    pub evas: Vec<String>,
    pub valid_from: Option<String>,
    pub valid_until: Option<String>,
}

impl HubTransferRule {
    /// Returns `true` if this hub rule is active on `service_date`.
    pub fn is_valid_on(&self, service_date: Option<ServiceDate>) -> bool {
        ValidityWindow::parse(self.valid_from.as_deref(), self.valid_until.as_deref())
            .is_ok_and(|w| w.contains(service_date))
    }

    /// Resolves `(walk_sec, floor_sec)` for a transfer between `from_zone` and `to_zone`.
    pub fn resolve(&self, from_zone: &str, to_zone: &str) -> (u32, u32) {
        self.resolve_on(from_zone, to_zone, None)
    }

    /// Resolves `(walk_sec, floor_sec)` for a transfer between `from_zone` and `to_zone`,
    /// filtering dated `zone_pairs` by `service_date`.
    pub fn resolve_on(
        &self,
        from_zone: &str,
        to_zone: &str,
        service_date: Option<ServiceDate>,
    ) -> (u32, u32) {
        let fz = from_zone.trim().to_ascii_lowercase();
        let tz = to_zone.trim().to_ascii_lowercase();
        self.resolve_norm_on(&fz, &tz, service_date)
    }

    pub fn resolve_norm_on(
        &self,
        fz: &str,
        tz: &str,
        service_date: Option<ServiceDate>,
    ) -> (u32, u32) {
        if fz == tz {
            if let Some(&pair) = self.zone_same_sec.get(fz) {
                return pair;
            }
            return (self.same_zone_sec, self.same_zone_floor_sec);
        }
        let lookup_pair = |a: &str, b: &str| -> Option<(u32, u32)> {
            self.zone_pairs.iter().find_map(|zp| {
                if !zp.is_valid_on(service_date) {
                    return None;
                }
                let pf = zp.from_zone.trim().to_ascii_lowercase();
                let pt = zp.to_zone.trim().to_ascii_lowercase();
                ((pf == a && pt == b) || (pf == b && pt == a))
                    .then_some((zp.walk_sec, zp.floor_sec))
            })
        };
        if let Some(pair) = lookup_pair(fz, tz) {
            return pair;
        }
        // Fallback for hubs like Berlin Hbf that define `oben <-> tief` without
        // an explicit `main` alias: treat `main` as `oben` when only `oben`/`tief` exist.
        let mf = if fz == "main" { "oben" } else { fz };
        let mt = if tz == "main" { "oben" } else { tz };
        if (mf != fz || mt != tz)
            && let Some(pair) = lookup_pair(mf, mt)
        {
            return pair;
        }
        (self.same_zone_sec, self.same_zone_floor_sec)
    }

    fn min_walk_sec(&self) -> u32 {
        let mut m = self.same_zone_sec;
        for &(w, _) in self.zone_same_sec.values() {
            m = m.min(w);
        }
        for zp in &self.zone_pairs {
            m = m.min(zp.walk_sec);
        }
        m
    }
}

/// Hub transfer walk rules keyed by normalized hub name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HubTransferRules {
    hubs: HashMap<String, HubTransferRule>,
}

impl HubTransferRules {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, hub_name: &str, rule: HubTransferRule) {
        let key = normalize_hub_name(hub_name);
        if !key.is_empty() {
            self.hubs.insert(key, rule);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.hubs.is_empty()
    }

    pub fn len(&self) -> usize {
        self.hubs.len()
    }

    pub fn get(&self, hub_name: &str) -> Option<&HubTransferRule> {
        let key = normalize_hub_name(hub_name);
        self.hubs.get(&key)
    }

    /// Global minimum walk seconds across all configured hub rules.
    pub fn min_walk_sec(&self) -> Option<u32> {
        self.hubs.values().map(HubTransferRule::min_walk_sec).min()
    }

    /// Compiles hub rules against a concrete [`Timetable`]'s cluster names,
    /// IFOPT prefixes, and EVA numbers into integer-keyed zone tables so hot-path
    /// routing lookups never allocate or lowercase strings.
    pub fn compile_for(&self, tt: &Timetable) -> CompiledHubTransfers {
        let mut by_cluster: HashMap<u32, CompiledClusterRule> = HashMap::new();
        let mut by_key: HashMap<String, Vec<u32>> = HashMap::new();
        let mut by_cluster_name: HashMap<String, Option<u32>> =
            HashMap::with_capacity(tt.clusters().len());
        let mut stop_zone: HashMap<u32, u8> = HashMap::new();
        let mut min_walk_sec: Option<u32> = None;

        let default_date = tt
            .primary_service_dates()
            .first()
            .and_then(ServiceDate::from_display);

        let mut by_ifopt: HashMap<String, (&str, &HubTransferRule)> = HashMap::new();
        let mut by_eva: HashMap<String, (&str, &HubTransferRule)> = HashMap::new();
        for (hub_key, rule) in &self.hubs {
            for pref in &rule.ifopt_prefixes {
                if let Some(norm) = ifopt_station_prefix(pref) {
                    by_ifopt.insert(norm, (hub_key.as_str(), rule));
                }
            }
            for eva in &rule.evas {
                if let Some(norm) = normalize_eva_ref(eva) {
                    by_eva.insert(norm, (hub_key.as_str(), rule));
                }
            }
        }

        let match_stop_ref = |s: &str| -> Option<(String, &HubTransferRule)> {
            if let Some(pref) = ifopt_station_prefix(s)
                && let Some(&(k, r)) = by_ifopt.get(&pref)
            {
                return Some((k.to_string(), r));
            }
            if let Some(eva) = normalize_eva_ref(s)
                && let Some(&(k, r)) = by_eva.get(&eva)
            {
                return Some((k.to_string(), r));
            }
            None
        };

        for (ci, cl) in tt.clusters().iter().enumerate() {
            let norm_cl = normalize_hub_name(&cl.name);
            if !norm_cl.is_empty() {
                by_cluster_name
                    .entry(norm_cl.clone())
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(ci as u32));
            }
            let matched = (!norm_cl.is_empty())
                .then(|| self.hubs.get(&norm_cl).map(|r| (norm_cl.clone(), r)))
                .flatten()
                .or_else(|| {
                    tt.stop(cl.anchor).and_then(|anchor| {
                        self.get(&anchor.name)
                            .map(|r| (normalize_hub_name(&anchor.name), r))
                    })
                })
                .or_else(|| {
                    tt.stop(cl.anchor).and_then(|anchor| {
                        anchor
                            .global_ref
                            .as_deref()
                            .and_then(&match_stop_ref)
                            .or_else(|| match_stop_ref(anchor.id.as_str()))
                    })
                })
                .or_else(|| {
                    cl.members.iter().find_map(|&m| {
                        let st = tt.stop(m)?;
                        st.global_ref
                            .as_deref()
                            .and_then(&match_stop_ref)
                            .or_else(|| match_stop_ref(st.id.as_str()))
                    })
                });
            let Some((hub_key, rule)) = matched else {
                continue;
            };
            by_key.entry(hub_key.clone()).or_default().push(ci as u32);
            let rw = rule.min_walk_sec();
            min_walk_sec = Some(min_walk_sec.map_or(rw, |cur| cur.min(rw)));

            // Assign compact integer zone ids per matched cluster (usually 1..4 zones).
            let mut zone_names: Vec<String> = Vec::new();
            let mut intern = |z: &str| -> u8 {
                let low = z.trim().to_ascii_lowercase();
                if let Some(idx) = zone_names.iter().position(|n| n == &low) {
                    idx as u8
                } else {
                    let idx = zone_names.len().min(u8::MAX as usize) as u8;
                    if zone_names.len() < u8::MAX as usize {
                        zone_names.push(low);
                    }
                    idx
                }
            };
            for &member in &cl.members {
                if let Some(st) = tt.stop(member) {
                    let z = detect_station_zone_for_hub(
                        &hub_key,
                        &st.name,
                        st.level,
                        st.platform_code.as_deref(),
                    );
                    let zid = intern(z);
                    stop_zone.insert(member.0, zid);
                }
            }
            let n_zones = zone_names.len();
            let mut matrix =
                vec![(rule.same_zone_sec, rule.same_zone_floor_sec); n_zones * n_zones];
            for (fi, fz) in zone_names.iter().enumerate() {
                for (ti, tz) in zone_names.iter().enumerate() {
                    if let Some(slot) = matrix.get_mut(fi * n_zones + ti) {
                        *slot = rule.resolve_norm_on(fz, tz, default_date);
                    }
                }
            }
            by_cluster.insert(
                ci as u32,
                CompiledClusterRule {
                    fallback: (rule.same_zone_sec, rule.same_zone_floor_sec),
                    n_zones,
                    zone_names,
                    matrix,
                    raw: rule.clone(),
                    hub_key,
                },
            );
        }
        CompiledHubTransfers {
            by_cluster,
            by_key,
            by_cluster_name,
            stop_zone,
            min_walk_sec,
            default_date,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CompiledClusterRule {
    fallback: (u32, u32),
    n_zones: usize,
    zone_names: Vec<String>,
    matrix: Vec<(u32, u32)>,
    raw: HubTransferRule,
    /// Normalized hub key (`normalize_hub_name`) of the matched rule.
    hub_key: String,
}

/// Precompiled per-`ClusterIdx` hub transfer overrides for zero-allocation routing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompiledHubTransfers {
    by_cluster: HashMap<u32, CompiledClusterRule>,
    /// `normalized hub key -> matched ClusterIdx values` (usually 1..2 clusters).
    by_key: HashMap<String, Vec<u32>>,
    /// `normalized cluster display name -> unique ClusterIdx` (`None` marks collisions
    /// across multiple cities so `hub_walks` never guesses an ambiguous station name).
    by_cluster_name: HashMap<String, Option<u32>>,
    stop_zone: HashMap<u32, u8>,
    min_walk_sec: Option<u32>,
    default_date: Option<ServiceDate>,
}

impl CompiledHubTransfers {
    pub fn is_empty(&self) -> bool {
        self.by_cluster.is_empty()
    }

    pub fn matched_clusters(&self) -> usize {
        self.by_cluster.len()
    }

    pub fn min_walk_sec(&self) -> Option<u32> {
        self.min_walk_sec
    }

    #[inline]
    fn stop_zone_name(&self, cluster_idx: u32, stop: StopIdx) -> Option<&str> {
        let rule = self.by_cluster.get(&cluster_idx)?;
        let &zid = self.stop_zone.get(&stop.0)?;
        rule.zone_names.get(zid as usize).map(String::as_str)
    }

    /// Resolves `(walk_sec, floor_sec)` for `from_stop` -> `to_stop` when both
    /// stops belong to the same cluster OR to separate clusters sharing the same
    /// `hub_key` (e.g., Stuttgart surface `de:08111:6115` <-> `(tief)` `de:08111:6118`),
    /// honoring `service_date` validity windows.
    pub fn resolve_transfer_on(
        &self,
        tt: &Timetable,
        from_stop: StopIdx,
        to_stop: StopIdx,
        service_date: Option<ServiceDate>,
    ) -> Option<(u32, u32)> {
        if self.by_cluster.is_empty() {
            return None;
        }
        let fc: ClusterIdx = tt.cluster_of(from_stop)?;
        let tc: ClusterIdx = tt.cluster_of(to_stop)?;
        let r_from = self.by_cluster.get(&fc.0)?;
        if !r_from.raw.is_valid_on(service_date) {
            return None;
        }
        if fc == tc {
            if service_date.is_none() || service_date == self.default_date {
                if let (Some(&fz), Some(&tz)) = (
                    self.stop_zone.get(&from_stop.0),
                    self.stop_zone.get(&to_stop.0),
                ) {
                    let idx = (fz as usize) * r_from.n_zones + (tz as usize);
                    return Some(r_from.matrix.get(idx).copied().unwrap_or(r_from.fallback));
                }
                return Some(r_from.fallback);
            }
            let fz = self.stop_zone_name(fc.0, from_stop).unwrap_or("main");
            let tz = self.stop_zone_name(tc.0, to_stop).unwrap_or("main");
            return Some(r_from.raw.resolve_norm_on(fz, tz, service_date));
        }
        let r_to = self.by_cluster.get(&tc.0)?;
        if r_from.hub_key != r_to.hub_key {
            return None;
        }
        let fz = self.stop_zone_name(fc.0, from_stop).unwrap_or("main");
        let tz = self.stop_zone_name(tc.0, to_stop).unwrap_or("main");
        Some(r_from.raw.resolve_norm_on(fz, tz, service_date))
    }

    /// Resolves `(walk_sec, floor_sec)` if `from_stop` and `to_stop` belong to
    /// the same cluster (zero-allocation fast path) or separate clusters sharing
    /// the same `hub_key` matching a configured hub rule.
    #[inline]
    pub fn resolve_same_cluster(
        &self,
        tt: &Timetable,
        from_stop: StopIdx,
        to_stop: StopIdx,
    ) -> Option<(u32, u32)> {
        if self.by_cluster.is_empty() {
            return None;
        }
        let fc: ClusterIdx = tt.cluster_of(from_stop)?;
        let tc: ClusterIdx = tt.cluster_of(to_stop)?;
        if fc != tc {
            return self.resolve_transfer_on(tt, from_stop, to_stop, self.default_date);
        }
        let rule = self.by_cluster.get(&fc.0)?;
        if !rule.raw.is_valid_on(self.default_date) {
            return None;
        }
        if let (Some(&fz), Some(&tz)) = (
            self.stop_zone.get(&from_stop.0),
            self.stop_zone.get(&to_stop.0),
        ) {
            let idx = (fz as usize) * rule.n_zones + (tz as usize);
            return Some(rule.matrix.get(idx).copied().unwrap_or(rule.fallback));
        }
        Some(rule.fallback)
    }

    /// Normalized hub key (`normalize_hub_name`) of the hub rule matched by `cluster`.
    pub fn hub_key_of(&self, cluster: ClusterIdx) -> Option<&str> {
        self.by_cluster.get(&cluster.0).map(|r| r.hub_key.as_str())
    }

    /// Clusters matched by the normalized hub key `key` (empty if unknown).
    pub fn clusters_for_hub_key(&self, key: &str) -> &[u32] {
        self.by_key.get(key).map_or(&[], Vec::as_slice)
    }

    /// Resolves `(walk_sec, floor_sec)` for a transfer by cluster id and zone labels.
    pub fn resolve_cluster(
        &self,
        cluster: ClusterIdx,
        from_zone: &str,
        to_zone: &str,
    ) -> Option<(u32, u32)> {
        let rule = self.by_cluster.get(&cluster.0)?;
        Some(rule.raw.resolve_on(from_zone, to_zone, self.default_date))
    }
}

/// Inclusive bounds (minutes) for a per-request user transfer walk override.
pub const USER_HUB_WALK_MIN_MINUTES: u32 = 1;
/// See [`USER_HUB_WALK_MIN_MINUTES`].
pub const USER_HUB_WALK_MAX_MINUTES: u32 = 60;

/// Stable public `override_key` for transfers inside `cluster`.
///
/// * Hub clusters matched by a `transfer_times.json` rule use the normalized hub key
///   ([`normalize_hub_name`], e.g. `"mannheim hbf"`), shared by all clusters of that hub.
/// * Every other cluster uses its anchor stop id (immutable GTFS `StopId`), which is
///   also resolvable as a plain stop id (the SPA's `station_id` fallback).
pub fn override_key_for_cluster(
    tt: &Timetable,
    hubs: Option<&CompiledHubTransfers>,
    cluster: ClusterIdx,
) -> Option<String> {
    if let Some(k) = hubs.and_then(|h| h.hub_key_of(cluster)) {
        return Some(k.to_string());
    }
    let cl = tt.cluster(cluster)?;
    Some(tt.stop(cl.anchor)?.id.to_string())
}

/// Per-request user transfer-walk overrides resolved onto timetable clusters.
///
/// A tiny overlay (a handful of clusters) consulted by `TimetableRtView` on top of the
/// timetable-wide [`CompiledHubTransfers`]; it never mutates shared state. All stored
/// walk values are **base** seconds (before `WalkPace` / K-sweep scaling).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UserHubWalks {
    by_cluster: HashMap<u32, (u32, Option<String>)>,
    /// Canonical `override_key -> base seconds` that actually resolved (echoed as
    /// `active_hub_walks`).
    applied: BTreeMap<String, u32>,
    min_sec: Option<u32>,
}

impl UserHubWalks {
    /// Resolves requested `(key, base_seconds)` pairs against `tt`.
    ///
    /// Key resolution order: normalized hub key (also tolerating the `" hbf"` suffix being
    /// omitted, e.g. `mannheim`), plain stop id (cluster of that stop), canonical
    /// `e<epoch>:<anchor>` cluster id, and unique normalized cluster display name (for
    /// stations not listed in `transfer_times.json`, e.g. `erfurt hbf` or `ulm hauptbahnhof`;
    /// ambiguous names shared by multiple clusters are ignored). Seconds are clamped to
    /// `[60 s, 3600 s]`; later duplicates of the same cluster win.
    pub fn resolve(
        tt: &Timetable,
        hubs: Option<&CompiledHubTransfers>,
        requested: &[(String, u32)],
    ) -> Self {
        let mut out = Self::default();
        for (raw_key, sec) in requested {
            let sec = (*sec).clamp(
                USER_HUB_WALK_MIN_MINUTES * 60,
                USER_HUB_WALK_MAX_MINUTES * 60,
            );
            let key = raw_key.trim();
            if key.is_empty() {
                continue;
            }
            let norm = normalize_hub_name(key);
            let mut clusters: Vec<u32> = Vec::new();
            if let Some(h) = hubs {
                let mut found = h.clusters_for_hub_key(&norm);
                let alias;
                if found.is_empty() && !norm.is_empty() && !norm.ends_with(" hbf") {
                    alias = format!("{norm} hbf");
                    found = h.clusters_for_hub_key(&alias);
                }
                clusters.extend_from_slice(found);
            }
            if clusters.is_empty()
                && let Some(c) = tt.stop_idx_str(key).and_then(|s| tt.cluster_of(s))
            {
                clusters.push(c.0);
            }
            if clusters.is_empty()
                && let Some((epoch_part, anchor)) = key.split_once(':')
                && let Some(epoch) = epoch_part
                    .strip_prefix('e')
                    .and_then(|n| n.parse::<u32>().ok())
                && let Ok(anchor) = StopId::new(anchor)
                && let Some(c) = tt.cluster_idx(&ClusterId::new(ClusterEpoch(epoch), anchor))
            {
                clusters.push(c.0);
            }
            if clusters.is_empty()
                && let Some(h) = hubs
                && !norm.is_empty()
            {
                let found = match h.by_cluster_name.get(&norm) {
                    Some(&slot) => slot,
                    None if !norm.ends_with(" hbf") => {
                        let alias = format!("{norm} hbf");
                        h.by_cluster_name.get(&alias).copied().flatten()
                    }
                    None => None,
                };
                if let Some(c) = found {
                    clusters.push(c);
                }
            }
            for c in clusters {
                let hub_key = hubs
                    .and_then(|h| h.hub_key_of(ClusterIdx(c)))
                    .map(str::to_string);
                out.by_cluster.insert(c, (sec, hub_key));
                if let Some(ok) = override_key_for_cluster(tt, hubs, ClusterIdx(c)) {
                    out.applied.insert(ok, sec);
                }
            }
        }
        out.min_sec = out.by_cluster.values().map(|&(s, _)| s).min();
        out
    }

    pub fn is_empty(&self) -> bool {
        self.by_cluster.is_empty()
    }

    /// Smallest override (base seconds) across all overridden clusters.
    pub fn min_walk_sec(&self) -> Option<u32> {
        self.min_sec
    }

    /// Canonical `override_key -> base seconds` actually applied.
    pub fn applied(&self) -> &BTreeMap<String, u32> {
        &self.applied
    }

    /// Overridden clusters (unordered).
    pub fn clusters(&self) -> impl Iterator<Item = ClusterIdx> + '_ {
        self.by_cluster.keys().map(|&c| ClusterIdx(c))
    }

    /// Base override seconds for a transfer between two stops of one overridden cluster
    /// or between two clusters sharing the same overridden `hub_key`.
    #[inline]
    pub fn walk_sec(&self, tt: &Timetable, from_stop: StopIdx, to_stop: StopIdx) -> Option<u32> {
        if self.by_cluster.is_empty() {
            return None;
        }
        let fc = tt.cluster_of(from_stop)?;
        let tc = tt.cluster_of(to_stop)?;
        let (sec, f_hub) = self.by_cluster.get(&fc.0)?;
        if fc == tc {
            return Some(*sec);
        }
        let (_, t_hub) = self.by_cluster.get(&tc.0)?;
        if f_hub.is_some() && f_hub == t_hub {
            Some(*sec)
        } else {
            None
        }
    }
}

/// Normalizes DELFI/GTFS station names so variants like `"Mannheim, Hauptbahnhof"`,
/// `"S+U Berlin Hauptbahnhof"`, `"Stuttgart Hauptbahnhof"`, `"Frankfurt (Main) Hbf"`,
/// and `"München Hbf"` match canonical keys in `data/transfer_times.json`.
pub fn normalize_hub_name(raw: &str) -> String {
    let mut folded = String::with_capacity(raw.len() + 4);
    for ch in raw.trim().chars() {
        match ch {
            'ä' | 'Ä' => folded.push_str("ae"),
            'ö' | 'Ö' => folded.push_str("oe"),
            'ü' | 'Ü' => folded.push_str("ue"),
            'ß' => folded.push_str("ss"),
            ',' | '/' | '-' | '(' | ')' | '.' | '+' => folded.push(' '),
            c if c.is_ascii_alphanumeric() || c.is_whitespace() => {
                folded.push(c.to_ascii_lowercase());
            }
            c => {
                for lc in c.to_lowercase() {
                    folded.push(lc);
                }
            }
        }
    }
    let mut tokens: Vec<&str> = Vec::new();
    for tok in folded.split_whitespace() {
        match tok {
            "am" => continue,
            "hauptbahnhof" => tokens.push("hbf"),
            other => tokens.push(other),
        }
    }
    // Strip leading transit-system mode prefixes ("S+U Berlin Hauptbahnhof" -> "berlin hbf")
    // while keeping genuine city names like "Ulm Hbf" untouched.
    if tokens.len() >= 4
        && matches!(
            (tokens.first().copied(), tokens.get(1).copied()),
            (Some("s"), Some("u")) | (Some("u"), Some("s"))
        )
    {
        tokens.drain(..2);
    } else if tokens.len() >= 3
        && matches!(tokens.first().copied(), Some("s" | "u"))
        && tokens.get(1).copied() != Some("bahn")
        && tokens
            .iter()
            .skip(2)
            .any(|&t| matches!(t, "hbf" | "bf" | "fernbahnhof" | "regionalbahnhof"))
    {
        tokens.remove(0);
    }
    // Strip trailing level qualifier if attached to the cluster name itself
    // (e.g. "Stuttgart Hauptbahnhof (tief)" -> "stuttgart hbf").
    while let Some(&last) = tokens.last() {
        if matches!(last, "tief" | "oben") && tokens.len() > 2 {
            tokens.pop();
        } else {
            break;
        }
    }
    tokens.join(" ")
}

#[inline]
fn is_raw_ifopt_like(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.first().is_some_and(u8::is_ascii_alphabetic)
        && bytes.get(1).is_some_and(u8::is_ascii_alphabetic)
        && bytes.get(2) == Some(&b':')
        && s.matches(':').count() >= 2
}

/// Normalizes an IFOPT stop reference (`trim`, lowercase, strips trailing `_G`).
pub fn normalize_ifopt_ref(raw: &str) -> Option<String> {
    let mut s = raw.trim().to_ascii_lowercase();
    while let Some(stripped) = s.strip_suffix("_g") {
        s = stripped.trim_end().to_string();
    }
    if is_raw_ifopt_like(&s) { Some(s) } else { None }
}

/// Extracts the station-level IFOPT prefix (e.g. `"de:08111:6115:0:1"` -> `"de:08111:6115"`,
/// preserving 4-segment `ch:1:sloid:<id>`).
pub fn ifopt_station_prefix(raw: &str) -> Option<String> {
    let norm = normalize_ifopt_ref(raw)?;
    let mut parts = norm.split(':');
    let (Some(p0), Some(p1), Some(p2)) = (parts.next(), parts.next(), parts.next()) else {
        return None;
    };
    if p0.is_empty() || p1.is_empty() || p2.is_empty() {
        return None;
    }
    if p0 == "ch" && p1 == "1" && p2 == "sloid" {
        let p3 = parts.next()?;
        if p3.is_empty() {
            return None;
        }
        return Some(format!("{p0}:{p1}:{p2}:{p3}"));
    }
    Some(format!("{p0}:{p1}:{p2}"))
}

/// Normalizes a 5..=12 digit EVA/UIC station code by stripping leading zeros.
pub fn normalize_eva_ref(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.len() < 5 || trimmed.len() > 12 {
        return None;
    }
    if !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let stripped = trimmed.trim_start_matches('0');
    if stripped.is_empty() {
        None
    } else {
        Some(stripped.to_string())
    }
}

fn strip_track_prefix(mut s: &str) -> &str {
    s = s.trim();
    for prefix in ["gleis ", "gl. ", "gl.", "gl ", "bstg. ", "bstg "] {
        if let Some(head) = s.get(..prefix.len())
            && head.eq_ignore_ascii_case(prefix)
            && let Some(rest) = s.get(prefix.len()..)
        {
            s = rest.trim_start();
            break;
        }
    }
    s
}

/// Normalizes a platform / `platform_code` string to its canonical base track
/// (`"de:08111:6118:0:101"` -> `"101"`, `"de:08111:6115"` -> `""`, `"4:2"` -> `"2"`,
/// `"6D-F"` -> `"6"`, `"S1"` -> `"S1"`).
pub fn normalize_platform_base(raw: &str) -> String {
    let mut s = raw.trim();
    if s.is_empty() {
        return String::new();
    }
    while let Some(stripped) = s.strip_suffix("_G").or_else(|| s.strip_suffix("_g")) {
        s = stripped.trim_end();
    }
    if s.is_empty() {
        return String::new();
    }

    if is_raw_ifopt_like(s) {
        let segments: Vec<&str> = s.split(':').collect();
        if segments.len() >= 5 {
            let Some(last) = segments
                .last()
                .map(|seg| seg.trim())
                .filter(|seg| !seg.is_empty())
            else {
                return String::new();
            };
            s = last;
        } else {
            return String::new();
        }
    } else {
        s = strip_track_prefix(s);
        if let Some((left, right)) = s.split_once(':')
            && !right.contains(':')
        {
            let left_t = left.trim();
            let right_t = right.trim();
            if left_t.is_empty() || right_t.is_empty() {
                return String::new();
            }
            s = right_t;
        }
    }

    s = strip_track_prefix(s);
    if s.is_empty() {
        return String::new();
    }
    let digit_len = s.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digit_len > 0
        && let Some(digits) = s.get(..digit_len)
    {
        return digits.to_string();
    }
    s.to_ascii_uppercase()
}

fn has_word(lower: &str, needle: &str) -> bool {
    lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|tok| tok == needle)
}

/// Parses a track number from `platform_code` (`5+`-segment IFOPTs, `<island>:<track>`,
/// `"Gleis 6D-F"` -> `Some(6)`), returning `None` on 3–4 segment station-level IFOPTs
/// (`"de:08111:6115"`) or non-numeric labels (`"S1"`).
pub fn parse_track_number(platform_code: Option<&str>) -> Option<u32> {
    let base = normalize_platform_base(platform_code?);
    if base.is_empty() {
        return None;
    }
    base.parse::<u32>().ok()
}

fn detect_station_zone_for_hub(
    hub_key: &str,
    stop_name: &str,
    level: LevelTag,
    platform_code: Option<&str>,
) -> &'static str {
    let z = detect_station_zone_with_platform(stop_name, level, platform_code);
    if z != "main" {
        return z;
    }
    if let Some(trk) = parse_track_number(platform_code) {
        if hub_key == "muenchen hbf" {
            if (5..=10).contains(&trk) {
                return "Gl.5-10";
            }
            if (27..=36).contains(&trk) {
                return "Gl.27-36";
            }
        } else if hub_key == "koeln messe deutz" && (11..=12).contains(&trk) {
            return "Gl.11-12";
        }
    }
    z
}

/// Detects the station transfer zone matching `data/transfer_times.json` zone keys
/// (including level tags, word-bounded level qualifiers, and platform-range wings).
pub fn detect_station_zone_with_platform(
    stop_name: &str,
    level: LevelTag,
    platform_code: Option<&str>,
) -> &'static str {
    let lower = stop_name.to_ascii_lowercase();
    if has_word(&lower, "albtalbahnhof") {
        return "Albtalbahnhof";
    }
    if has_word(&lower, "vorplatz") {
        return "Vorplatz";
    }
    if lower.contains("s-bahn") || lower.contains("s bahn") {
        return "S-Bahn";
    }
    if let Some(trk) = parse_track_number(platform_code) {
        if lower.contains("münchen") || lower.contains("muenchen") {
            if (5..=10).contains(&trk) {
                return "Gl.5-10";
            }
            if (27..=36).contains(&trk) {
                return "Gl.27-36";
            }
        }
        if lower.contains("deutz") && (11..=12).contains(&trk) {
            return "Gl.11-12";
        }
    }
    match level {
        LevelTag::Tief => "tief",
        LevelTag::Oben => "oben",
        _ => {
            if has_word(&lower, "tief") {
                "tief"
            } else if has_word(&lower, "oben") {
                "oben"
            } else {
                "main"
            }
        }
    }
}

/// Convenience wrapper without platform code.
pub fn detect_station_zone(stop_name: &str, level: LevelTag) -> &'static str {
    detect_station_zone_with_platform(stop_name, level, None)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use chrono::NaiveDate;
    use rtr_core::{OpenLicense, TzId};
    use rtr_timetable::{LocationKind, RawStop, TimetableBuilder, TransferPolicy};

    #[test]
    fn normalize_hub_name_matches_delfi_and_canonical_keys() {
        assert_eq!(
            normalize_hub_name("Stuttgart Hauptbahnhof"),
            "stuttgart hbf"
        );
        assert_eq!(
            normalize_hub_name("Stuttgart Hauptbahnhof (tief)"),
            "stuttgart hbf"
        );
        assert_eq!(normalize_hub_name("S+U Berlin Hauptbahnhof"), "berlin hbf");
        assert_eq!(normalize_hub_name("Berlin Hbf"), "berlin hbf");
        assert_eq!(normalize_hub_name("Ulm Hbf"), "ulm hbf");
        assert_eq!(normalize_hub_name("S Berlin Hbf"), "berlin hbf");
        assert_eq!(normalize_hub_name("Mannheim, Hauptbahnhof"), "mannheim hbf");
        assert_eq!(normalize_hub_name("München Hbf"), "muenchen hbf");
        assert_eq!(normalize_hub_name("München Hauptbahnhof"), "muenchen hbf");
        assert_eq!(
            normalize_hub_name("Frankfurt (Main) Hbf"),
            "frankfurt main hbf"
        );
        assert_eq!(
            normalize_hub_name("Frankfurt am Main, Hauptbahnhof"),
            "frankfurt main hbf"
        );
        assert_eq!(normalize_hub_name("Köln Messe/Deutz"), "koeln messe deutz");
        assert_eq!(
            normalize_hub_name("Frankfurt am Main Flughafen Fernbahnhof"),
            normalize_hub_name("Frankfurt (Main) Flughafen Fernbahnhof")
        );
        // Must not falsely collapse distinct suburban stations onto Hbf.
        assert_ne!(
            normalize_hub_name("Mannheim-Friedrichsfeld"),
            normalize_hub_name("Mannheim Hbf")
        );
        assert_ne!(
            normalize_hub_name("Stuttgart"),
            normalize_hub_name("Stuttgart Hauptbahnhof")
        );
    }

    #[test]
    fn parse_track_number_handles_ifopt_and_island_track() {
        assert_eq!(parse_track_number(Some("de:08111:6118:0:101")), Some(101));
        assert_eq!(parse_track_number(Some("de:07334:35001:4:2")), Some(2));
        assert_eq!(parse_track_number(Some("de:08111:6115")), None);
        assert_eq!(parse_track_number(Some("de:08111:6115:0")), None);
        assert_eq!(parse_track_number(Some("de:08111:6115_G")), None);
        assert_eq!(parse_track_number(Some("4:2")), Some(2));
        assert_eq!(parse_track_number(Some("1:15")), Some(15));
        assert_eq!(parse_track_number(Some("8:15a")), Some(15));
        assert_eq!(parse_track_number(Some("6D-F")), Some(6));
        assert_eq!(parse_track_number(Some("Gleis 101a-c")), Some(101));
        assert_eq!(parse_track_number(Some("S1")), None);
        assert_eq!(normalize_platform_base("S1"), "S1");
    }

    #[test]
    fn validity_window_evaluates_inclusive_month_and_day_bounds() {
        let win = ValidityWindow::parse(Some("2026-01"), Some("2027-12")).unwrap();
        assert!(!win.contains(Some(ServiceDate::from_ymd(2025, 12, 31).unwrap())));
        assert!(win.contains(Some(ServiceDate::from_ymd(2026, 1, 1).unwrap())));
        assert!(win.contains(Some(ServiceDate::from_ymd(2027, 12, 31).unwrap())));
        assert!(!win.contains(Some(ServiceDate::from_ymd(2028, 1, 1).unwrap())));

        assert!(ValidityWindow::parse(Some("2028-01"), Some("2027-12")).is_err());
    }

    #[test]
    fn detect_zone_handles_word_boundaries_and_platform_ranges() {
        assert_eq!(
            detect_station_zone("Stuttgart Tiefgarage", LevelTag::Surface),
            "main"
        );
        assert_eq!(
            detect_station_zone("Stuttgart Hauptbahnhof (tief)", LevelTag::Surface),
            "tief"
        );
        assert_eq!(
            detect_station_zone_with_platform("München Hbf", LevelTag::Surface, Some("7")),
            "Gl.5-10"
        );
        assert_eq!(
            detect_station_zone_with_platform("München Hbf", LevelTag::Surface, Some("31")),
            "Gl.27-36"
        );
        assert_eq!(
            detect_station_zone_with_platform("Köln Messe/Deutz", LevelTag::Surface, Some("11")),
            "Gl.11-12"
        );
    }

    #[test]
    fn hub_rule_resolves_zone_pairs_and_berlin_main_oben_alias() {
        let rule = HubTransferRule {
            same_zone_sec: 420,
            same_zone_floor_sec: 240,
            zone_same_sec: BTreeMap::from([("tief".to_string(), (180, 120))]),
            zone_pairs: vec![HubZonePairRule {
                from_zone: "main".to_string(),
                to_zone: "tief".to_string(),
                walk_sec: 720,
                floor_sec: 420,
                valid_from: None,
                valid_until: Some("2027-12".to_string()),
            }],
            ..HubTransferRule::default()
        };
        assert_eq!(rule.resolve("main", "main"), (420, 240));
        assert_eq!(rule.resolve("tief", "tief"), (180, 120));
        assert_eq!(rule.resolve("main", "tief"), (720, 420));
        assert_eq!(rule.resolve("tief", "main"), (720, 420));
        assert_eq!(
            rule.resolve_on(
                "main",
                "tief",
                Some(ServiceDate::from_ymd(2027, 12, 31).unwrap())
            ),
            (720, 420)
        );
        assert_eq!(
            rule.resolve_on(
                "main",
                "tief",
                Some(ServiceDate::from_ymd(2028, 1, 1).unwrap())
            ),
            (420, 240)
        );

        let berlin = HubTransferRule {
            same_zone_sec: 360,
            same_zone_floor_sec: 180,
            zone_same_sec: BTreeMap::new(),
            zone_pairs: vec![HubZonePairRule {
                from_zone: "oben".to_string(),
                to_zone: "tief".to_string(),
                walk_sec: 540,
                floor_sec: 300,
                ..HubZonePairRule::default()
            }],
            ..HubTransferRule::default()
        };
        assert_eq!(berlin.resolve("main", "tief"), (540, 300));
        assert_eq!(berlin.resolve("tief", "main"), (540, 300));
    }

    #[test]
    fn ifopt_fallback_and_cross_cluster_resolution_bridge_stuttgart_surface_and_tief() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                rtr_core::FeedId::new("delfi").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "h".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        // Two stops > 150 m apart forming two distinct clusters, both named without "Stuttgart".
        let s_surf = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08111:6115:0:15").unwrap(),
                name: "Hauptbahnhof".to_string(),
                lat: 48.7834,
                lon: 9.1802,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("15".to_string()),
                global_ref: Some("de:08111:6115:0:15".to_string()),
            })
            .unwrap();
        let s_tief = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08111:6118:0:101").unwrap(),
                name: "Hauptbahnhof (tief)".to_string(),
                lat: 48.7858,
                lon: 9.1802,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Tief,
                platform_code: Some("101".to_string()),
                global_ref: Some("de:08111:6118:0:101".to_string()),
            })
            .unwrap();
        let tt = b.build().unwrap();
        let s_surf = StopIdx(s_surf);
        let s_tief = StopIdx(s_tief);
        assert_ne!(tt.cluster_of(s_surf), tt.cluster_of(s_tief));

        let mut rules = HubTransferRules::new();
        rules.insert(
            "stuttgart hbf",
            HubTransferRule {
                same_zone_sec: 420,
                same_zone_floor_sec: 240,
                zone_same_sec: BTreeMap::from([("tief".to_string(), (180, 120))]),
                zone_pairs: vec![HubZonePairRule {
                    from_zone: "main".to_string(),
                    to_zone: "tief".to_string(),
                    walk_sec: 720,
                    floor_sec: 420,
                    valid_from: None,
                    valid_until: Some("2027-12".to_string()),
                }],
                ifopt_prefixes: vec!["de:08111:6115".to_string(), "de:08111:6118".to_string()],
                evas: vec!["8000096".to_string()],
                ..HubTransferRule::default()
            },
        );
        let compiled = rules.compile_for(&tt);
        assert_eq!(compiled.matched_clusters(), 2);
        assert_eq!(compiled.clusters_for_hub_key("stuttgart hbf").len(), 2);

        let d2026 = ServiceDate::from_display(&NaiveDate::from_ymd_opt(2026, 12, 22).unwrap());
        let d2028 = ServiceDate::from_display(&NaiveDate::from_ymd_opt(2028, 1, 15).unwrap());
        assert_eq!(
            compiled.resolve_transfer_on(&tt, s_surf, s_tief, d2026),
            Some((720, 420))
        );
        assert_eq!(
            compiled.resolve_transfer_on(&tt, s_tief, s_surf, d2026),
            Some((720, 420))
        );
        assert_eq!(
            compiled.resolve_same_cluster(&tt, s_surf, s_tief),
            Some((720, 420))
        );
        assert_eq!(
            compiled.resolve_transfer_on(&tt, s_surf, s_tief, d2028),
            Some((420, 240))
        );

        let user = UserHubWalks::resolve(&tt, Some(&compiled), &[("stuttgart hbf".into(), 600)]);
        assert_eq!(user.walk_sec(&tt, s_surf, s_tief), Some(600));
    }
}
