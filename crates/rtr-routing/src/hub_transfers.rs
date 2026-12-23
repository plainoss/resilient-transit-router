//! Normalized hub transfer walk rules (`data/transfer_times.json`) compiled
//! against a [`Timetable`]'s cluster table for zero-allocation O(1) routing
//! and API lookups.

use std::collections::{BTreeMap, HashMap};

use rtr_core::{ClusterEpoch, ClusterId, LevelTag, StopId};
use rtr_timetable::{ClusterIdx, StopIdx, Timetable};

/// Directed/undirected zone-pair transfer walk override within a hub.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubZonePairRule {
    pub from_zone: String,
    pub to_zone: String,
    pub walk_sec: u32,
    pub floor_sec: u32,
}

/// Transfer walk rules for one major station hub.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubTransferRule {
    pub same_zone_sec: u32,
    pub same_zone_floor_sec: u32,
    /// `zone_lower -> (walk_sec, floor_sec)`.
    pub zone_same_sec: BTreeMap<String, (u32, u32)>,
    pub zone_pairs: Vec<HubZonePairRule>,
}

impl HubTransferRule {
    /// Resolves `(walk_sec, floor_sec)` for a transfer between `from_zone` and `to_zone`.
    pub fn resolve(&self, from_zone: &str, to_zone: &str) -> (u32, u32) {
        let fz = from_zone.trim().to_ascii_lowercase();
        let tz = to_zone.trim().to_ascii_lowercase();
        self.resolve_norm(&fz, &tz)
    }

    fn resolve_norm(&self, fz: &str, tz: &str) -> (u32, u32) {
        if fz == tz {
            if let Some(&pair) = self.zone_same_sec.get(fz) {
                return pair;
            }
            return (self.same_zone_sec, self.same_zone_floor_sec);
        }
        let lookup_pair = |a: &str, b: &str| -> Option<(u32, u32)> {
            self.zone_pairs.iter().find_map(|zp| {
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

    /// Compiles hub rules against a concrete [`Timetable`]'s cluster names
    /// into integer-keyed zone tables so hot-path routing lookups never allocate
    /// or lowercase strings.
    pub fn compile_for(&self, tt: &Timetable) -> CompiledHubTransfers {
        let mut by_cluster: HashMap<u32, CompiledClusterRule> = HashMap::new();
        let mut by_key: HashMap<String, Vec<u32>> = HashMap::new();
        let mut stop_zone: HashMap<u32, u8> = HashMap::new();
        let mut min_walk_sec: Option<u32> = None;

        for (ci, cl) in tt.clusters().iter().enumerate() {
            let matched = self
                .get(&cl.name)
                .map(|r| (normalize_hub_name(&cl.name), r))
                .or_else(|| {
                    tt.stop(cl.anchor).and_then(|anchor| {
                        self.get(&anchor.name)
                            .map(|r| (normalize_hub_name(&anchor.name), r))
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
                    let z = detect_station_zone_with_platform(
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
                        *slot = rule.resolve_norm(fz, tz);
                    }
                }
            }
            by_cluster.insert(
                ci as u32,
                CompiledClusterRule {
                    fallback: (rule.same_zone_sec, rule.same_zone_floor_sec),
                    n_zones,
                    matrix,
                    raw: rule.clone(),
                    hub_key,
                },
            );
        }
        CompiledHubTransfers {
            by_cluster,
            by_key,
            stop_zone,
            min_walk_sec,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CompiledClusterRule {
    fallback: (u32, u32),
    n_zones: usize,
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
    stop_zone: HashMap<u32, u8>,
    min_walk_sec: Option<u32>,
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

    /// Resolves `(walk_sec, floor_sec)` if `from_stop` and `to_stop` belong to
    /// the same cluster matching a configured hub rule (zero heap allocations).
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
            return None;
        }
        let rule = self.by_cluster.get(&fc.0)?;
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
        Some(rule.raw.resolve(from_zone, to_zone))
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
    by_cluster: HashMap<u32, u32>,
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
    /// `e<epoch>:<anchor>` cluster id. Unresolvable keys are ignored. Seconds are clamped to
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
            let mut clusters: Vec<u32> = Vec::new();
            if let Some(h) = hubs {
                let norm = normalize_hub_name(key);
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
            for c in clusters {
                out.by_cluster.insert(c, sec);
                if let Some(ok) = override_key_for_cluster(tt, hubs, ClusterIdx(c)) {
                    out.applied.insert(ok, sec);
                }
            }
        }
        out.min_sec = out.by_cluster.values().copied().min();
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

    /// Base override seconds for a transfer between two stops of one overridden cluster.
    #[inline]
    pub fn walk_sec(&self, tt: &Timetable, from_stop: StopIdx, to_stop: StopIdx) -> Option<u32> {
        if self.by_cluster.is_empty() {
            return None;
        }
        let fc = tt.cluster_of(from_stop)?;
        let tc = tt.cluster_of(to_stop)?;
        if fc != tc {
            return None;
        }
        self.by_cluster.get(&fc.0).copied()
    }
}

/// Normalizes DELFI/GTFS station names so variants like `"Mannheim, Hauptbahnhof"`,
/// `"Stuttgart Hauptbahnhof"`, `"Frankfurt (Main) Hbf"`, and `"München Hbf"`
/// match canonical keys in `data/transfer_times.json`.
pub fn normalize_hub_name(raw: &str) -> String {
    let mut folded = String::with_capacity(raw.len() + 4);
    for ch in raw.trim().chars() {
        match ch {
            'ä' | 'Ä' => folded.push_str("ae"),
            'ö' | 'Ö' => folded.push_str("oe"),
            'ü' | 'Ü' => folded.push_str("ue"),
            'ß' => folded.push_str("ss"),
            ',' | '/' | '-' | '(' | ')' | '.' => folded.push(' '),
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

fn has_word(lower: &str, needle: &str) -> bool {
    lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|tok| tok == needle)
}

fn parse_track_number(platform_code: Option<&str>) -> Option<u32> {
    let raw = platform_code?.trim();
    if raw.is_empty() {
        return None;
    }
    let digits: String = raw
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse::<u32>().ok()
    }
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
mod tests {
    use super::*;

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
            }],
        };
        assert_eq!(rule.resolve("main", "main"), (420, 240));
        assert_eq!(rule.resolve("tief", "tief"), (180, 120));
        assert_eq!(rule.resolve("main", "tief"), (720, 420));
        assert_eq!(rule.resolve("tief", "main"), (720, 420));

        let berlin = HubTransferRule {
            same_zone_sec: 360,
            same_zone_floor_sec: 180,
            zone_same_sec: BTreeMap::new(),
            zone_pairs: vec![HubZonePairRule {
                from_zone: "oben".to_string(),
                to_zone: "tief".to_string(),
                walk_sec: 540,
                floor_sec: 300,
            }],
        };
        assert_eq!(berlin.resolve("main", "tief"), (540, 300));
        assert_eq!(berlin.resolve("tief", "main"), (540, 300));
    }
}
