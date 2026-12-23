//! Normalized hub transfer walk rules (`data/transfer_times.json`) compiled
//! against a [`Timetable`]'s cluster table for O(1) routing and API lookups.

use std::collections::{BTreeMap, HashMap};

use rtr_core::LevelTag;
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
        if fz == tz {
            if let Some(&pair) = self.zone_same_sec.get(&fz) {
                return pair;
            }
            return (self.same_zone_sec, self.same_zone_floor_sec);
        }
        for zp in &self.zone_pairs {
            let pf = zp.from_zone.trim().to_ascii_lowercase();
            let pt = zp.to_zone.trim().to_ascii_lowercase();
            if (pf == fz && pt == tz) || (pf == tz && pt == fz) {
                return (zp.walk_sec, zp.floor_sec);
            }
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

    /// Compiles hub rules against a concrete [`Timetable`]'s cluster names.
    pub fn compile_for(&self, tt: &Timetable) -> CompiledHubTransfers {
        let mut by_cluster: HashMap<u32, HubTransferRule> = HashMap::new();
        let mut min_walk_sec: Option<u32> = None;
        for (ci, cl) in tt.clusters().iter().enumerate() {
            if let Some(rule) = self.get(&cl.name) {
                let rw = rule.min_walk_sec();
                min_walk_sec = Some(min_walk_sec.map_or(rw, |cur| cur.min(rw)));
                by_cluster.insert(ci as u32, rule.clone());
            } else {
                // Also match against the cluster anchor stop name in case cluster
                // naming differs from the primary station label.
                if let Some(anchor) = tt.stop(cl.anchor)
                    && let Some(rule) = self.get(&anchor.name)
                {
                    let rw = rule.min_walk_sec();
                    min_walk_sec = Some(min_walk_sec.map_or(rw, |cur| cur.min(rw)));
                    by_cluster.insert(ci as u32, rule.clone());
                }
            }
        }
        CompiledHubTransfers {
            by_cluster,
            min_walk_sec,
        }
    }
}

/// Precompiled per-`ClusterIdx` hub transfer overrides for zero-allocation routing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompiledHubTransfers {
    by_cluster: HashMap<u32, HubTransferRule>,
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
    /// the same cluster matching a configured hub rule.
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
        let fs = tt.stop(from_stop)?;
        let ts = tt.stop(to_stop)?;
        let fz = detect_station_zone(&fs.name, fs.level);
        let tz = detect_station_zone(&ts.name, ts.level);
        Some(rule.resolve(fz, tz))
    }

    /// Resolves `(walk_sec, floor_sec)` for a transfer by cluster id and zone labels.
    pub fn resolve_cluster(
        &self,
        cluster: ClusterIdx,
        from_zone: &str,
        to_zone: &str,
    ) -> Option<(u32, u32)> {
        let rule = self.by_cluster.get(&cluster.0)?;
        Some(rule.resolve(from_zone, to_zone))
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

/// Detects the station transfer zone matching `data/transfer_times.json` zone keys.
pub fn detect_station_zone(stop_name: &str, level: LevelTag) -> &'static str {
    let lower = stop_name.to_ascii_lowercase();
    if lower.contains("albtalbahnhof") {
        return "Albtalbahnhof";
    }
    if lower.contains("vorplatz") {
        return "Vorplatz";
    }
    if lower.contains("s-bahn") || lower.contains("s bahn") {
        return "S-Bahn";
    }
    match level {
        LevelTag::Tief => "tief",
        LevelTag::Oben => "oben",
        _ => {
            if lower.contains("tief") {
                "tief"
            } else if lower.contains("oben") {
                "oben"
            } else {
                "main"
            }
        }
    }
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
    }

    #[test]
    fn hub_rule_resolves_zone_pairs_and_same_zone() {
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
    }
}
