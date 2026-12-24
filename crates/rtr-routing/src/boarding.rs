//! Layers 2–4 Boarding Position Suggestion engine:
//! - 1D station/track/portal/`Ne 5`/sector index (`data/platform_layouts.json`)
//! - Strict segment reversal counting via `(ifopt_prefix, normalized_track, level)`
//! - Sign-consistent longitudinal coordinate mapping `s(u)` + symmetric central-portal exemption
//! - Tier A (`FormationProvider`) / Tier B (`Ne 5` + fleet lengths + *Flügelzug* coupling + `UnitTopology`) / Tier C (structural prior)
//! - 21-point probabilistic optimizer with strict abstention & `portion_warning`

use std::collections::{HashMap, HashSet};

use rtr_core::{GatedPayload, JourneyUidV2, LevelTag, OpenPayload, WalkPace};
use rtr_timetable::haversine_m;
use rtr_timetable::rt_overlay::RtCouplingKind;
use serde::{Deserialize, Serialize};

use crate::hub_transfers::{
    CompiledHubTransfers, ServiceDate, ValidityWindow, ifopt_station_prefix, normalize_eva_ref,
    normalize_hub_name, normalize_platform_base,
};
use crate::raptor::CandidateTransitLeg;
use crate::timetable_view::{TimetableView, ViewCouplingKind, ViewStopTime};

/// Direction-anchored boarding position bucket relative to the train's travel
/// direction at the boarding station.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoardingBucket {
    Front,
    Middle,
    Back,
}

/// Confidence/evidence tier backing a [`BoardingPositionSuggestion`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoardingTier {
    TierA,
    TierB,
    TierC,
}

/// Structured boarding position guidance attached to a transit leg / transfer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoardingPositionSuggestion {
    /// Direction-anchored position relative to the train's travel direction at boarding.
    pub bucket: BoardingBucket,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sector_range: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coach_range: Option<String>,
    pub estimated_savings_m: u32,
    pub estimated_savings_sec: u32,
    pub tier: BoardingTier,
    pub confidence: f64,
    pub rationale: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub portion_note: Option<String>,
}

/// Output of boarding evaluation for one leg, allowing unknown-order
/// *Flügelzug* splits to emit a neutral `portion_warning` without fabricating
/// a `BoardingBucket`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LegBoardingAdvice {
    pub boarding_suggestion: Option<BoardingPositionSuggestion>,
    pub portion_warning: Option<String>,
}

/// Provenance source tag in `data/platform_layouts.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayoutProvenance {
    Curated,
    OpenstationNetex,
    Osm,
    DelfiPathways,
}

/// Exit/transfer portal category along a platform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PortalKind {
    ConcourseHead,
    Underpass,
    Overpass,
    Stairs,
    Escalator,
    Elevator,
    Ramp,
    LevelExit,
}

fn default_portal_weight() -> f64 {
    1.0
}

fn default_level_surface() -> String {
    "surface".to_string()
}

fn default_zone_main() -> String {
    "main".to_string()
}

/// One pedestrian exit or transfer portal along a 1D platform axis `s in [0, L]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExitPortal {
    pub s_m: f64,
    pub kind: PortalKind,
    #[serde(default)]
    pub connects_zones: Vec<String>,
    #[serde(default)]
    pub connects_tracks: Vec<String>,
    #[serde(default)]
    pub step_free: bool,
    #[serde(default = "default_portal_weight")]
    pub weight: f64,
}

/// Ril 301 `Ne 5` stopping board (*Haltetafel*) along a platform.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ne5Board {
    pub s_m: f64,
    #[serde(default)]
    pub caption_m: Option<u32>,
    pub toward_increasing_s: bool,
}

/// Verified platform sector span (`A..G`) along `s in [0, L]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SectorSpan {
    pub label: String,
    pub s_start_m: f64,
    pub s_end_m: f64,
}

/// Per-track physical 1D layout record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackLayout {
    pub track: String,
    #[serde(default)]
    pub ifopt_prefixes: Vec<String>,
    #[serde(default = "default_level_surface")]
    pub level: String,
    #[serde(default = "default_zone_main")]
    pub zone: String,
    #[serde(default)]
    pub island_group: Option<String>,
    pub length_m: f64,
    #[serde(default)]
    pub is_stub_end: bool,
    #[serde(default)]
    pub buffer_stop_s_m: Option<f64>,
    #[serde(default)]
    pub axis_bearing_deg: Option<f64>,
    #[serde(default)]
    pub portals: Vec<ExitPortal>,
    #[serde(default)]
    pub ne5_boards: Vec<Ne5Board>,
    #[serde(default)]
    pub sectors: Vec<SectorSpan>,
    #[serde(default)]
    pub provenance: Option<LayoutProvenance>,
    #[serde(default)]
    pub license_tag: Option<String>,
    #[serde(default)]
    pub valid_from: Option<String>,
    #[serde(default)]
    pub valid_until: Option<String>,
}

/// Station-level container of 1D platform track layouts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StationLayout {
    #[serde(default)]
    pub eva: Option<String>,
    #[serde(default)]
    pub ifopt_prefixes: Vec<String>,
    pub name: String,
    #[serde(default)]
    pub hub_key: Option<String>,
    #[serde(default)]
    pub valid_from: Option<String>,
    #[serde(default)]
    pub valid_until: Option<String>,
    #[serde(default)]
    pub provenance: Option<LayoutProvenance>,
    #[serde(default)]
    pub license_tag: Option<String>,
    #[serde(default)]
    pub tracks: Vec<TrackLayout>,
}

/// Root JSON document for `data/platform_layouts.json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PlatformLayoutsConfig {
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub stations: Vec<StationLayout>,
}

impl PlatformLayoutsConfig {
    /// Parses and validates `data/platform_layouts.json` content.
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let cfg: Self =
            serde_json::from_str(raw).map_err(|e| format!("platform_layouts parse error: {e}"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates coordinate bounds, bearings, levels, and validity windows.
    pub fn validate(&self) -> Result<(), String> {
        for (si, st) in self.stations.iter().enumerate() {
            ValidityWindow::parse(st.valid_from.as_deref(), st.valid_until.as_deref())
                .map_err(|e| format!("station[{si}] ({}): {e}", st.name))?;
            for (ti, tr) in st.tracks.iter().enumerate() {
                if !tr.length_m.is_finite() || tr.length_m <= 0.0 {
                    return Err(format!(
                        "station[{si}] ({}) track[{ti}] ({}): length_m must be finite > 0",
                        st.name, tr.track
                    ));
                }
                let lvl = tr.level.trim().to_ascii_lowercase();
                if !matches!(lvl.as_str(), "surface" | "tief" | "oben") {
                    return Err(format!(
                        "station[{si}] ({}) track[{ti}] ({}): invalid level '{}'",
                        st.name, tr.track, tr.level
                    ));
                }
                if let Some(bs) = tr.buffer_stop_s_m
                    && (!bs.is_finite() || bs < 0.0 || bs > tr.length_m)
                {
                    return Err(format!(
                        "station[{si}] ({}) track[{ti}] ({}): buffer_stop_s_m {bs} outside [0, {}]",
                        st.name, tr.track, tr.length_m
                    ));
                }
                if let Some(b) = tr.axis_bearing_deg
                    && (!b.is_finite() || !(0.0..360.0).contains(&b))
                {
                    return Err(format!(
                        "station[{si}] ({}) track[{ti}] ({}): axis_bearing_deg {b} outside [0, 360)",
                        st.name, tr.track
                    ));
                }
                for (pi, p) in tr.portals.iter().enumerate() {
                    if !p.s_m.is_finite() || p.s_m < 0.0 || p.s_m > tr.length_m {
                        return Err(format!(
                            "station[{si}] ({}) track[{ti}] ({}) portal[{pi}] s_m {} outside [0, {}]",
                            st.name, tr.track, p.s_m, tr.length_m
                        ));
                    }
                    if !p.weight.is_finite() || p.weight < 0.0 {
                        return Err(format!(
                            "station[{si}] ({}) track[{ti}] ({}) portal[{pi}] negative/non-finite weight",
                            st.name, tr.track
                        ));
                    }
                }
                for (ni, n) in tr.ne5_boards.iter().enumerate() {
                    if !n.s_m.is_finite() || n.s_m < 0.0 || n.s_m > tr.length_m {
                        return Err(format!(
                            "station[{si}] ({}) track[{ti}] ({}) ne5[{ni}] s_m {} outside [0, {}]",
                            st.name, tr.track, n.s_m, tr.length_m
                        ));
                    }
                }
                for (sci, sec) in tr.sectors.iter().enumerate() {
                    if !sec.s_start_m.is_finite()
                        || !sec.s_end_m.is_finite()
                        || sec.s_start_m < 0.0
                        || sec.s_start_m >= sec.s_end_m
                        || sec.s_end_m > tr.length_m
                    {
                        return Err(format!(
                            "station[{si}] ({}) track[{ti}] ({}) sector[{sci}] invalid span [{}..{}]",
                            st.name, tr.track, sec.s_start_m, sec.s_end_m
                        ));
                    }
                }
                ValidityWindow::parse(tr.valid_from.as_deref(), tr.valid_until.as_deref())
                    .map_err(|e| {
                        format!(
                            "station[{si}] ({}) track[{ti}] ({}): {e}",
                            st.name, tr.track
                        )
                    })?;
            }
        }
        Ok(())
    }
}

/// Live coach position span from Tier A formation data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoachSpan {
    pub label: String,
    #[serde(default)]
    pub sector: Option<String>,
    pub s_start_m: f64,
    pub s_end_m: f64,
}

/// Tier A live vehicle sequence / consist formation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainFormation {
    pub train_length_m: f64,
    #[serde(default)]
    pub coaches: Vec<CoachSpan>,
    #[serde(default)]
    pub sectors: Vec<SectorSpan>,
    /// `true` if front (`u = 0`) sits at the smaller `s_m` end of `coaches`,
    /// `false` at the larger `s_m` end, or `None` to align with `travel_sign`.
    #[serde(default)]
    pub front_is_s0: Option<bool>,
    #[serde(default)]
    pub source_feed: Option<String>,
}

/// License-preserving wrapper for live consist formations (`OpenPayload` for
/// open feeds like `opentransportdata.swiss` `CcBy4`, `GatedPayload` for
/// commercial feeds).
#[derive(Debug, Clone, PartialEq)]
pub enum LicensedFormation {
    Open(OpenPayload<TrainFormation>),
    Gated(GatedPayload<TrainFormation>),
}

impl LicensedFormation {
    /// Borrows the inner [`TrainFormation`] without unwrapping or downgrading
    /// license tags.
    #[inline]
    pub fn as_formation(&self) -> &TrainFormation {
        match self {
            Self::Open(p) => p.inner(),
            Self::Gated(p) => p.inner(),
        }
    }
}

/// Provider trait for Tier A live vehicle sequence / consist data.
pub trait FormationProvider: Send + Sync {
    fn formation_for_trip(
        &self,
        journey_uid: Option<&JourneyUidV2>,
        trip_idx: u32,
        service_date: Option<ServiceDate>,
        at_stop: &str,
    ) -> Option<LicensedFormation>;
}

/// Default OSS implementation when no live consist feed is configured.
#[derive(Debug, Clone, Default)]
pub struct NoopFormationProvider;

impl FormationProvider for NoopFormationProvider {
    fn formation_for_trip(
        &self,
        _journey_uid: Option<&JourneyUidV2>,
        _trip_idx: u32,
        _service_date: Option<ServiceDate>,
        _at_stop: &str,
    ) -> Option<LicensedFormation> {
        None
    }
}

/// Shared context passed into [`crate::meat::score_candidates_with_context`]
/// and boarding position guidance helpers.
pub struct BoardingScoringContext<'a> {
    pub view: &'a dyn TimetableView,
    pub platform_layouts: &'a PlatformLayoutIndex,
    pub formation_provider: &'a dyn FormationProvider,
    pub hub_transfers: Option<&'a CompiledHubTransfers>,
}

impl<'a> BoardingScoringContext<'a> {
    pub fn new(
        view: &'a dyn TimetableView,
        platform_layouts: &'a PlatformLayoutIndex,
        formation_provider: &'a dyn FormationProvider,
    ) -> Self {
        Self {
            view,
            platform_layouts,
            formation_provider,
            hub_transfers: None,
        }
    }

    pub fn with_hub_transfers(mut self, hub_transfers: Option<&'a CompiledHubTransfers>) -> Self {
        self.hub_transfers = hub_transfers;
        self
    }

    /// Physical sprint floor (seconds) for an intermediate transfer, used when
    /// computing `guided_transfer_catch_probs` so boarding guidance never bypasses
    /// the station's physical floor.
    pub fn hub_floor_sec(&self, from_stop: u32, to_stop: u32, base_walk_sec: u32) -> u32 {
        if let Some(ht) = self.hub_transfers {
            let fc = self.view.cluster_of_stop(from_stop);
            let tc = self.view.cluster_of_stop(to_stop);
            if let (Some(fc_id), Some(tc_id)) = (fc, tc) {
                if fc_id == tc_id
                    && let Some(cidx) = self.view.cluster_idx(fc_id)
                {
                    let fz = crate::hub_transfers::detect_station_zone_with_platform(
                        self.view.stop_name(from_stop),
                        self.view.stop_level(from_stop),
                        self.view.stop_platform_code(from_stop),
                    );
                    let tz = crate::hub_transfers::detect_station_zone_with_platform(
                        self.view.stop_name(to_stop),
                        self.view.stop_level(to_stop),
                        self.view.stop_platform_code(to_stop),
                    );
                    if let Some((_, floor)) =
                        ht.resolve_cluster(rtr_timetable::ClusterIdx(cidx), fz, tz)
                    {
                        return floor;
                    }
                } else if let (Some(fc_idx), Some(tc_idx)) =
                    (self.view.cluster_idx(fc_id), self.view.cluster_idx(tc_id))
                    && let (Some(fk), Some(tk)) = (
                        ht.hub_key_of(rtr_timetable::ClusterIdx(fc_idx)),
                        ht.hub_key_of(rtr_timetable::ClusterIdx(tc_idx)),
                    )
                    && fk == tk
                {
                    let fz = crate::hub_transfers::detect_station_zone_with_platform(
                        self.view.stop_name(from_stop),
                        self.view.stop_level(from_stop),
                        self.view.stop_platform_code(from_stop),
                    );
                    let tz = crate::hub_transfers::detect_station_zone_with_platform(
                        self.view.stop_name(to_stop),
                        self.view.stop_level(to_stop),
                        self.view.stop_platform_code(to_stop),
                    );
                    if let Some((_, floor)) =
                        ht.resolve_cluster(rtr_timetable::ClusterIdx(fc_idx), fz, tz)
                    {
                        return floor;
                    }
                }
            }
        }
        (f64::from(base_walk_sec) * 0.55).round().max(90.0) as u32
    }
}

const DEFAULT_KOPFBAHNHOF_KEYS: [&str; 14] = [
    "bayreuth hbf",
    "frankfurt main hbf",
    "freudenstadt hbf",
    "hamburg altona",
    "hof hbf",
    "kassel hbf",
    "kiel hbf",
    "leipzig hbf",
    "lindau insel",
    "luebeck travemuende strand",
    "muenchen hbf",
    "stralsund hbf",
    "stuttgart hbf",
    "wiesbaden hbf",
];

#[derive(Debug, Clone)]
enum TrackLookup<'a> {
    Exact {
        station: &'a StationLayout,
        track: &'a TrackLayout,
    },
    StationWithoutTrack {
        station: &'a StationLayout,
    },
    Expired,
    NotFound,
}

/// Compiled multi-key station/track index for O(1) runtime boarding lookups.
#[derive(Debug, Clone, Default)]
pub struct PlatformLayoutIndex {
    stations: Vec<StationLayout>,
    by_eva: HashMap<String, Vec<usize>>,
    by_ifopt: HashMap<String, Vec<usize>>,
    by_hub_key: HashMap<String, Vec<usize>>,
    p_swap_by_hub_cat: HashMap<String, HashMap<String, f64>>,
    kopfbahnhof_keys: HashSet<String>,
}

impl PlatformLayoutIndex {
    /// Compiles a validated [`PlatformLayoutsConfig`] into an index.
    pub fn compile(config: PlatformLayoutsConfig) -> Self {
        let mut by_eva: HashMap<String, Vec<usize>> = HashMap::new();
        let mut by_ifopt: HashMap<String, Vec<usize>> = HashMap::new();
        let mut by_hub_key: HashMap<String, Vec<usize>> = HashMap::new();

        for (idx, st) in config.stations.iter().enumerate() {
            if let Some(eva) = st.eva.as_deref().and_then(normalize_eva_ref) {
                by_eva.entry(eva).or_default().push(idx);
            }
            for pref in &st.ifopt_prefixes {
                if let Some(norm) = ifopt_station_prefix(pref) {
                    by_ifopt.entry(norm).or_default().push(idx);
                }
            }
            for tr in &st.tracks {
                for pref in &tr.ifopt_prefixes {
                    if let Some(norm) = ifopt_station_prefix(pref) {
                        let list = by_ifopt.entry(norm).or_default();
                        if !list.contains(&idx) {
                            list.push(idx);
                        }
                    }
                }
            }
            if let Some(hk) = st.hub_key.as_deref() {
                let norm = normalize_hub_name(hk);
                if !norm.is_empty() {
                    by_hub_key.entry(norm).or_default().push(idx);
                }
            }
            let name_key = normalize_hub_name(&st.name);
            if !name_key.is_empty() && name_key != "hbf" && name_key != "hauptbahnhof" {
                let list = by_hub_key.entry(name_key).or_default();
                if !list.contains(&idx) {
                    list.push(idx);
                }
            }
        }

        let kopfbahnhof_keys = DEFAULT_KOPFBAHNHOF_KEYS
            .iter()
            .map(|k| normalize_hub_name(k))
            .collect();

        Self {
            stations: config.stations,
            by_eva,
            by_ifopt,
            by_hub_key,
            p_swap_by_hub_cat: HashMap::new(),
            kopfbahnhof_keys,
        }
    }

    pub fn stations(&self) -> &[StationLayout] {
        &self.stations
    }

    pub fn is_empty(&self) -> bool {
        self.stations.is_empty()
    }

    pub fn with_p_swap(mut self, p_swap: HashMap<String, HashMap<String, f64>>) -> Self {
        self.p_swap_by_hub_cat = p_swap;
        self
    }

    pub fn with_kopfbahnhof_keys(mut self, keys: HashSet<String>) -> Self {
        self.kopfbahnhof_keys = keys;
        self
    }

    /// Parses `p_swap_by_hub_cat` from `data/hub_platforms.json` content.
    pub fn parse_hub_platforms_p_swap(
        raw_json: &str,
    ) -> Result<HashMap<String, HashMap<String, f64>>, String> {
        #[derive(Deserialize)]
        struct HubPlatformsDoc {
            #[serde(default)]
            p_swap_by_hub_cat: HashMap<String, HashMap<String, f64>>,
        }
        let doc: HubPlatformsDoc =
            serde_json::from_str(raw_json).map_err(|e| format!("hub_platforms parse: {e}"))?;
        let mut out = HashMap::new();
        for (hub, cats) in doc.p_swap_by_hub_cat {
            let norm_hub = normalize_hub_name(&hub);
            let mut clean_cats = HashMap::new();
            for (cat, p) in cats {
                if p.is_finite() {
                    clean_cats.insert(cat.trim().to_ascii_uppercase(), p.clamp(0.0, 1.0));
                }
            }
            if !norm_hub.is_empty() {
                out.insert(norm_hub, clean_cats);
            }
        }
        Ok(out)
    }

    /// Parses `kopfbahnhof_keys` from `data/cross_border_stations.json` content.
    pub fn parse_kopfbahnhof_keys(raw_json: &str) -> Result<HashSet<String>, String> {
        #[derive(Deserialize)]
        struct CrossBorderDoc {
            #[serde(default)]
            kopfbahnhof_keys: Vec<String>,
        }
        let doc: CrossBorderDoc =
            serde_json::from_str(raw_json).map_err(|e| format!("cross_border parse: {e}"))?;
        Ok(doc
            .kopfbahnhof_keys
            .into_iter()
            .map(|k| normalize_hub_name(&k))
            .filter(|k| !k.is_empty())
            .collect())
    }

    fn p_swap_for(&self, station: &StationLayout, service_class: &str) -> f64 {
        let key = station
            .hub_key
            .as_deref()
            .map(normalize_hub_name)
            .unwrap_or_else(|| normalize_hub_name(&station.name));
        let cat = service_class.trim().to_ascii_uppercase();
        self.p_swap_by_hub_cat
            .get(&key)
            .and_then(|m| m.get(&cat).copied())
            .unwrap_or(0.0)
            .clamp(0.0, 0.85)
    }

    fn candidate_station_indices(
        &self,
        ifopt_pref: Option<&str>,
        eva: Option<&str>,
        stop_name: &str,
        cluster_name: Option<&str>,
    ) -> Vec<usize> {
        if let Some(pref) = ifopt_pref
            && let Some(idxs) = self.by_ifopt.get(pref)
        {
            return idxs.clone();
        }
        if let Some(ev) = eva
            && let Some(idxs) = self.by_eva.get(ev)
        {
            return idxs.clone();
        }
        for name in [Some(stop_name), cluster_name].into_iter().flatten() {
            let norm = normalize_hub_name(name);
            if !norm.is_empty()
                && norm != "hbf"
                && norm != "hauptbahnhof"
                && let Some(idxs) = self.by_hub_key.get(&norm)
            {
                return idxs.clone();
            }
        }
        Vec::new()
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_track_with_refs<'a>(
        &'a self,
        ifopt_pref: Option<&str>,
        eva: Option<&str>,
        stop_name: &str,
        cluster_name: Option<&str>,
        track_base: &str,
        level: LevelTag,
        service_date: Option<ServiceDate>,
    ) -> TrackLookup<'a> {
        let candidates = self.candidate_station_indices(ifopt_pref, eva, stop_name, cluster_name);
        if candidates.is_empty() {
            return TrackLookup::NotFound;
        }
        let target_level = level_to_str(level, stop_name);
        let mut saw_station = false;
        let mut saw_expired = false;

        for idx in candidates {
            let Some(st) = self.stations.get(idx) else {
                continue;
            };
            saw_station = true;
            let st_valid =
                ValidityWindow::parse(st.valid_from.as_deref(), st.valid_until.as_deref())
                    .is_ok_and(|w| w.contains(service_date));
            if !st_valid {
                saw_expired = true;
                continue;
            }
            if !track_base.is_empty() {
                let mut found_expired_track = false;
                for tr in &st.tracks {
                    if normalize_platform_base(&tr.track) != track_base {
                        continue;
                    }
                    if !tr.level.eq_ignore_ascii_case(target_level) {
                        continue;
                    }
                    if let Some(pref) = ifopt_pref
                        && !tr.ifopt_prefixes.is_empty()
                        && !tr
                            .ifopt_prefixes
                            .iter()
                            .filter_map(|p| ifopt_station_prefix(p))
                            .any(|p| p == pref)
                    {
                        continue;
                    }
                    let tr_valid =
                        ValidityWindow::parse(tr.valid_from.as_deref(), tr.valid_until.as_deref())
                            .is_ok_and(|w| w.contains(service_date));
                    if tr_valid {
                        return TrackLookup::Exact {
                            station: st,
                            track: tr,
                        };
                    }
                    found_expired_track = true;
                }
                if found_expired_track {
                    saw_expired = true;
                    continue;
                }
            }
            return TrackLookup::StationWithoutTrack { station: st };
        }
        if saw_station && saw_expired {
            TrackLookup::Expired
        } else {
            TrackLookup::NotFound
        }
    }

    /// Resolves `(ifopt_prefix, eva, normalized_track, level)` for a stop event
    /// on `view`, preferring live `platform_ifopt_at` and `track_at` over static
    /// `stop_platform_code`.
    fn resolve_stop_event_lookup<'a>(
        &'a self,
        view: &dyn TimetableView,
        trip: Option<u32>,
        pos: Option<usize>,
        stop_idx: u32,
        service_date: Option<ServiceDate>,
    ) -> (TrackLookup<'a>, Option<String>, LevelTag, String) {
        let stop_id_str = view.stop_id(stop_idx).map(|s| s.as_str()).unwrap_or("");
        let global_ref = view.stop_global_ref(stop_idx);
        let static_plat = view.stop_platform_code(stop_idx);
        let stop_name = view.stop_name(stop_idx);
        let cluster_name = view.cluster_name(stop_idx);
        let level = view.stop_level(stop_idx);

        let live_ifopt = match (trip, pos) {
            (Some(t), Some(p)) => view.platform_ifopt_at(t, p),
            _ => None,
        };
        let live_track = match (trip, pos) {
            (Some(t), Some(p)) => view.track_at(t, p),
            _ => None,
        };

        let ifopt_pref = live_ifopt
            .as_deref()
            .and_then(ifopt_station_prefix)
            .or_else(|| global_ref.and_then(ifopt_station_prefix))
            .or_else(|| ifopt_station_prefix(stop_id_str));
        let eva = global_ref
            .and_then(normalize_eva_ref)
            .or_else(|| normalize_eva_ref(stop_id_str));

        let track_base = live_ifopt
            .as_deref()
            .map(normalize_platform_base)
            .filter(|t| !t.is_empty())
            .or_else(|| {
                live_track
                    .as_deref()
                    .map(normalize_platform_base)
                    .filter(|t| !t.is_empty())
            })
            .or_else(|| {
                static_plat
                    .map(normalize_platform_base)
                    .filter(|t| !t.is_empty())
            })
            .or_else(|| {
                let b = normalize_platform_base(stop_id_str);
                (!b.is_empty() && ifopt_station_prefix(stop_id_str).is_some()).then_some(b)
            })
            .unwrap_or_default();

        let lookup = self.resolve_track_with_refs(
            ifopt_pref.as_deref(),
            eva.as_deref(),
            stop_name,
            cluster_name,
            &track_base,
            level,
            service_date,
        );
        (lookup, ifopt_pref, level, track_base)
    }

    /// Returns `Some(true)` if the stop/track is a stub-end (*Kopfbahnhof* bay track),
    /// `Some(false)` if it is a through-track, or `None` if unknown or expired.
    pub fn is_stub_end_at(
        &self,
        view: &dyn TimetableView,
        trip: Option<u32>,
        pos: Option<usize>,
        stop_idx: u32,
        service_date: Option<ServiceDate>,
    ) -> Option<bool> {
        let (lookup, ifopt_pref, level, _track_base) =
            self.resolve_stop_event_lookup(view, trip, pos, stop_idx, service_date);
        let stop_name = view.stop_name(stop_idx);
        let eff_level_str = level_to_str(level, stop_name);
        match lookup {
            TrackLookup::Exact { track, .. } => Some(track.is_stub_end),
            TrackLookup::Expired => None,
            TrackLookup::StationWithoutTrack { station } => {
                let matching: Vec<&TrackLayout> = station
                    .tracks
                    .iter()
                    .filter(|tr| {
                        tr.level.eq_ignore_ascii_case(eff_level_str)
                            && ValidityWindow::parse(
                                tr.valid_from.as_deref(),
                                tr.valid_until.as_deref(),
                            )
                            .is_ok_and(|w| w.contains(service_date))
                            && match ifopt_pref.as_deref() {
                                Some(pref) if !tr.ifopt_prefixes.is_empty() => tr
                                    .ifopt_prefixes
                                    .iter()
                                    .filter_map(|p| ifopt_station_prefix(p))
                                    .any(|p| p == pref),
                                _ => true,
                            }
                    })
                    .collect();
                if matching.is_empty() {
                    if eff_level_str == "tief" {
                        return Some(false);
                    }
                    return None;
                }
                let first = matching[0].is_stub_end;
                if matching.iter().all(|t| t.is_stub_end == first) {
                    Some(first)
                } else {
                    None
                }
            }
            TrackLookup::NotFound => {
                if eff_level_str == "tief" {
                    return Some(false);
                }
                for name in [Some(stop_name), view.cluster_name(stop_idx)]
                    .into_iter()
                    .flatten()
                {
                    let norm = normalize_hub_name(name);
                    if !norm.is_empty()
                        && norm != "hbf"
                        && norm != "hauptbahnhof"
                        && self.kopfbahnhof_keys.contains(&norm)
                    {
                        return Some(true);
                    }
                }
                None
            }
        }
    }

    /// Returns `true` when two stops/tracks at a transfer share the same physical
    /// platform island (`TrackLayout::island_group` or matching `<island>:` tag).
    #[allow(clippy::too_many_arguments)]
    pub fn is_same_island(
        &self,
        view: &dyn TimetableView,
        stop_a: u32,
        track_a_override: Option<&str>,
        stop_b: u32,
        track_b_override: Option<&str>,
        service_date: Option<ServiceDate>,
    ) -> bool {
        if stop_a == stop_b {
            return false;
        }
        let level_a = view.stop_level(stop_a);
        let level_b = view.stop_level(stop_b);
        if level_a != level_b {
            return false;
        }
        let raw_a = track_a_override.or_else(|| view.stop_platform_code(stop_a));
        let raw_b = track_b_override.or_else(|| view.stop_platform_code(stop_b));

        // 1. Check `PlatformLayoutIndex` `island_group`.
        let resolve_ig = |stop: u32, raw_trk: Option<&str>| -> Option<(String, String)> {
            let sid = view.stop_id(stop).map(|s| s.as_str()).unwrap_or("");
            let gref = view.stop_global_ref(stop);
            let ifopt_pref = raw_trk
                .and_then(ifopt_station_prefix)
                .or_else(|| gref.and_then(ifopt_station_prefix))
                .or_else(|| ifopt_station_prefix(sid));
            let eva = gref
                .and_then(normalize_eva_ref)
                .or_else(|| normalize_eva_ref(sid));
            let tb = raw_trk
                .map(normalize_platform_base)
                .filter(|t| !t.is_empty())
                .or_else(|| {
                    let b = normalize_platform_base(sid);
                    (!b.is_empty() && ifopt_station_prefix(sid).is_some()).then_some(b)
                })
                .unwrap_or_default();
            if tb.is_empty() {
                return None;
            }
            if let TrackLookup::Exact { station, track } = self.resolve_track_with_refs(
                ifopt_pref.as_deref(),
                eva.as_deref(),
                view.stop_name(stop),
                view.cluster_name(stop),
                &tb,
                view.stop_level(stop),
                service_date,
            ) && let Some(ig) = &track.island_group
            {
                let st_key = station
                    .hub_key
                    .clone()
                    .unwrap_or_else(|| normalize_hub_name(&station.name));
                return Some((st_key, ig.clone()));
            }
            None
        };

        if let (Some((sa, ia)), Some((sb, ib))) =
            (resolve_ig(stop_a, raw_a), resolve_ig(stop_b, raw_b))
            && sa == sb
            && ia == ib
        {
            return true;
        }

        // 2. Fallback: DELFI `<island>:<track>` raw platform codes within the same cluster.
        if let (Some(ca), Some(cb)) = (view.cluster_of_stop(stop_a), view.cluster_of_stop(stop_b))
            && ca == cb
            && let (Some(ra), Some(rb)) = (raw_a, raw_b)
            && let (Some(ia), Some(ib)) = (parse_island_prefix(ra), parse_island_prefix(rb))
        {
            return ia == ib && normalize_platform_base(ra) != normalize_platform_base(rb);
        }

        false
    }
}

fn parse_island_prefix(raw: &str) -> Option<&str> {
    let s = raw.trim();
    let (left, right) = s.split_once(':')?;
    if left.contains(':') || right.contains(':') {
        return None;
    }
    let l = left.trim();
    let r = right.trim();
    (!l.is_empty() && !r.is_empty()).then_some(l)
}

fn level_to_str(level: LevelTag, stop_name: &str) -> &'static str {
    match level {
        LevelTag::Tief => "tief",
        LevelTag::Oben => "oben",
        LevelTag::Surface => {
            let low = stop_name.to_ascii_lowercase();
            if low
                .split(|c: char| !c.is_alphanumeric())
                .any(|t| t == "tief")
            {
                "tief"
            } else if low
                .split(|c: char| !c.is_alphanumeric())
                .any(|t| t == "oben")
            {
                "oben"
            } else {
                "surface"
            }
        }
        LevelTag::Other(_) => "surface",
    }
}

/// Counts stub-end reversals strictly across intermediate stops `(board_pos + 1)..alight_pos`.
pub fn count_segment_reversals(
    view: &dyn TimetableView,
    layout_index: &PlatformLayoutIndex,
    trip_idx: u32,
    board_pos: usize,
    alight_pos: usize,
    service_date: Option<ServiceDate>,
) -> u32 {
    if alight_pos <= board_pos + 1 {
        return 0;
    }
    let stop_times = view.trip_stop_times(trip_idx);
    let mut reversals = 0u32;
    for pos in (board_pos + 1)..alight_pos {
        let Some(st) = stop_times.get(pos) else {
            break;
        };
        if layout_index.is_stub_end_at(view, Some(trip_idx), Some(pos), st.stop, service_date)
            == Some(true)
        {
            reversals = reversals.saturating_add(1);
        }
    }
    reversals
}

/// Physical consist unit topology.
#[derive(Debug, Clone, PartialEq)]
pub enum UnitTopology {
    /// Single unit or trainset with continuous interior gangway (walkable end-to-end).
    ContinuousGangway,
    /// Multiple coupled trainsets without interior gangway between units.
    SeparateNonGangwayUnits {
        unit_len_m: f64,
        n_units: u8,
        /// `0` = front unit at boarding, `n_units - 1` = rear unit at boarding,
        /// `None` when passenger's unit is unknown (both units continue to destination).
        passenger_unit_index: Option<u8>,
    },
}

/// Result of static no-`block_id` implicit wing-train coupling detection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImplicitWingCoupling {
    pub kind: ViewCouplingKind,
    pub at_pos: usize,
    pub at_stop: u32,
    pub peer_trip: u32,
    pub peer_dest_name: String,
}

fn service_class_family(sc: &str) -> &'static str {
    match sc.trim().to_ascii_uppercase().as_str() {
        "ICE" | "ECE" | "TGV" => "ICE",
        "IC" | "EC" | "NJ" | "EN" | "RJ" | "RJX" => "IC",
        "RE" | "RB" | "MEX" | "IRE" | "FEX" | "ERX" | "STB" | "REG" | "R" => "REG",
        "S" => "S",
        "BUS" | "TRAM" | "STR" | "U" | "SUBWAY" | "METRO" | "FERRY" | "SHIP" | "TAXI" | "SEV" => {
            "NON_RAIL"
        }
        _ => "OTHER",
    }
}

fn is_non_rail_service_class(sc: &str) -> bool {
    service_class_family(sc) == "NON_RAIL"
}

fn track_code_for_stop_pos(
    view: &dyn TimetableView,
    trip: u32,
    pos: usize,
    stop_idx: u32,
) -> String {
    view.platform_ifopt_at(trip, pos)
        .as_deref()
        .map(normalize_platform_base)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            view.track_at(trip, pos)
                .as_deref()
                .map(normalize_platform_base)
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            view.stop_platform_code(stop_idx)
                .map(normalize_platform_base)
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_default()
}

/// Detects wing-train (*Flügelzug*) split/join couplings even when GTFS lacks
/// `block_id` (e.g. `RE14a` `017699` + `RE14b` `017697` sharing `>= 2` consecutive
/// `(cluster, sched_arr ± 60s, sched_dep ± 60s)` calls with empty or matching
/// normalized base tracks before diverging/joining).
pub fn detect_implicit_wing_couplings(
    view: &dyn TimetableView,
    trip_idx: u32,
) -> Vec<ImplicitWingCoupling> {
    let Some(meta) = view.trip_meta(trip_idx) else {
        return Vec::new();
    };
    let my_fam = service_class_family(&meta.service_class);
    if my_fam == "NON_RAIL" {
        return Vec::new();
    }
    let my_date = view.trip_service_date(trip_idx);
    let my_stops = view.trip_stop_times(trip_idx);
    if my_stops.len() < 2 {
        return Vec::new();
    }

    let cluster_key_at = |stop_idx: u32| -> String {
        view.cluster_of_stop(stop_idx)
            .map(|c| c.to_string())
            .unwrap_or_else(|| format!("s:{stop_idx}"))
    };

    let my_clusters: Vec<String> = my_stops.iter().map(|st| cluster_key_at(st.stop)).collect();
    let my_tracks: Vec<String> = my_stops
        .iter()
        .enumerate()
        .map(|(p, st)| track_code_for_stop_pos(view, trip_idx, p, st.stop))
        .collect();

    // Collect candidate partner trips sharing any stop cluster along the route within ±60s.
    let mut candidate_trips: HashSet<u32> = HashSet::new();
    let mut seen_routes: HashSet<(u32, u32)> = HashSet::new();
    for st in &my_stops {
        let Some(cid) = view.cluster_of_stop(st.stop) else {
            // Also check routes at stop directly when cluster_of_stop is unavailable.
            for (r, rpos) in view.routes_at_stop(st.stop) {
                if seen_routes.insert((r, rpos)) {
                    for t in view.route_trips(r) {
                        if t != trip_idx {
                            candidate_trips.insert(t);
                        }
                    }
                }
            }
            continue;
        };
        let target_arr = st.sched_arr.get();
        let target_dep = st.sched_dep.get();
        let min_t_sec = target_arr.min(target_dep) - 60;
        let max_t_sec = target_arr.max(target_dep) + 60;
        for acc in view.cluster_access_stops(cid) {
            for (r, rpos) in view.routes_at_stop(acc.stop) {
                if !seen_routes.insert((r, rpos)) {
                    continue;
                }
                if let Some((first_t, n_t)) = view.route_trip_range(r)
                    && view.route_is_fifo_static(r)
                {
                    let min_t = rtr_core::SchedEpoch::from_utc(min_t_sec);
                    let start = view
                        .first_route_trip_at_or_after(r, rpos as usize, min_t)
                        .unwrap_or(0);
                    for k in start..n_t {
                        let t = first_t.saturating_add(k);
                        if let Some(dep) = view.trip_sched_dep_at(t, rpos as usize)
                            && dep.get() > max_t_sec + 1800
                        {
                            break;
                        }
                        if t != trip_idx {
                            candidate_trips.insert(t);
                        }
                    }
                } else {
                    for t in view.route_trips(r) {
                        if t != trip_idx {
                            candidate_trips.insert(t);
                        }
                    }
                }
            }
        }
    }

    let mut out = Vec::new();
    for peer in candidate_trips {
        let Some(pmeta) = view.trip_meta(peer) else {
            continue;
        };
        if service_class_family(&pmeta.service_class) != my_fam {
            continue;
        }
        if let (Some(d1), Some(d2)) = (my_date, view.trip_service_date(peer))
            && d1 != d2
        {
            continue;
        }
        let peer_stops = view.trip_stop_times(peer);
        if peer_stops.len() < 2 {
            continue;
        }
        let peer_clusters: Vec<String> = peer_stops
            .iter()
            .map(|st| cluster_key_at(st.stop))
            .collect();
        let peer_tracks: Vec<String> = peer_stops
            .iter()
            .enumerate()
            .map(|(p, st)| track_code_for_stop_pos(view, peer, p, st.stop))
            .collect();

        let cluster_track_match = |mi: usize, pi: usize| -> bool {
            if my_clusters[mi] != peer_clusters[pi] {
                return false;
            }
            let mt = &my_tracks[mi];
            let pt = &peer_tracks[pi];
            mt.is_empty() || pt.is_empty() || mt == pt
        };

        let interior_match = |mi: usize, pi: usize| -> bool {
            if !cluster_track_match(mi, pi) {
                return false;
            }
            let ms = &my_stops[mi];
            let ps = &peer_stops[pi];
            (ms.sched_arr.get() - ps.sched_arr.get()).abs() <= 60
                && (ms.sched_dep.get() - ps.sched_dep.get()).abs() <= 60
        };

        // At a Split divergence stop, both units arrive together (`|arr_a - arr_b| <= 60`)
        // while departures may be staggered (e.g. +180 s at Eutingen im Gäu).
        let split_boundary_match = |mi: usize, pi: usize| -> bool {
            if !cluster_track_match(mi, pi) {
                return false;
            }
            if mi + 1 >= my_stops.len()
                || pi + 1 >= peer_stops.len()
                || my_clusters[mi + 1] == peer_clusters[pi + 1]
            {
                return false;
            }
            let ms = &my_stops[mi];
            let ps = &peer_stops[pi];
            (ms.sched_arr.get() - ps.sched_arr.get()).abs() <= 60
                && (ms.sched_dep.get() - ps.sched_dep.get()).abs() <= 1800
        };

        // At a Join convergence stop, units arrive staggered and depart coupled together (`|dep_a - dep_b| <= 60`).
        let join_boundary_match = |mi: usize, pi: usize| -> bool {
            if !cluster_track_match(mi, pi) {
                return false;
            }
            if mi == 0 || pi == 0 || my_clusters[mi - 1] == peer_clusters[pi - 1] {
                return false;
            }
            let ms = &my_stops[mi];
            let ps = &peer_stops[pi];
            (ms.sched_dep.get() - ps.sched_dep.get()).abs() <= 60
                && (ms.sched_arr.get() - ps.sched_arr.get()).abs() <= 1800
        };

        // Find longest contiguous matching run `(m_start..=m_end, p_start..=p_end)`
        // allowing a Join boundary at `m_start` and/or Split boundary at `m_end`.
        let mut best_run: Option<(usize, usize, usize)> = None;
        for mi in 0..my_stops.len() {
            for pi in 0..peer_stops.len() {
                if !interior_match(mi, pi) && !join_boundary_match(mi, pi) {
                    continue;
                }
                let mut len = 1usize;
                while mi + len < my_stops.len() && pi + len < peer_stops.len() {
                    if interior_match(mi + len, pi + len) {
                        len += 1;
                    } else if split_boundary_match(mi + len, pi + len) {
                        len += 1;
                        break;
                    } else {
                        break;
                    }
                }
                if len >= 2 && best_run.is_none_or(|(_, _, bl)| len > bl) {
                    best_run = Some((mi, pi, len));
                }
            }
        }
        let Some((m_start, p_start, run_len)) = best_run else {
            continue;
        };
        let m_end = m_start + run_len - 1;
        let p_end = p_start + run_len - 1;
        let peer_dest_name = peer_stops
            .last()
            .map(|st| view.stop_name(st.stop).to_string())
            .unwrap_or_default();

        // Split at end of shared run if BOTH trips continue to distinct next clusters.
        if m_end + 1 < my_stops.len()
            && p_end + 1 < peer_stops.len()
            && my_clusters[m_end + 1] != peer_clusters[p_end + 1]
        {
            out.push(ImplicitWingCoupling {
                kind: ViewCouplingKind::Split,
                at_pos: m_end,
                at_stop: my_stops[m_end].stop,
                peer_trip: peer,
                peer_dest_name: peer_dest_name.clone(),
            });
        }
        // Join at start of shared run if BOTH trips came from distinct prior clusters.
        if m_start > 0 && p_start > 0 && my_clusters[m_start - 1] != peer_clusters[p_start - 1] {
            out.push(ImplicitWingCoupling {
                kind: ViewCouplingKind::Join,
                at_pos: m_start,
                at_stop: my_stops[m_start].stop,
                peer_trip: peer,
                peer_dest_name,
            });
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct FleetSpec {
    min_len_m: f64,
    nom_len_m: f64,
    max_len_m: f64,
    unit_len_m: f64,
    n_units: u8,
    continuous_gangway: bool,
}

fn infer_fleet_spec(
    service_class: &str,
    line_name: &str,
    has_coupled_wing: bool,
    platform_len_m: f64,
) -> FleetSpec {
    let sc = service_class.trim().to_ascii_uppercase();
    let ln = line_name.trim().to_ascii_uppercase();
    match sc.as_str() {
        "ICE" | "ECE" => {
            if has_coupled_wing || ln.contains("ICE 2") || ln.contains("ICE 3") {
                let n = if platform_len_m >= 380.0 && (has_coupled_wing || platform_len_m >= 410.0)
                {
                    2
                } else {
                    1
                };
                if n == 2 {
                    return FleetSpec {
                        min_len_m: 346.0,
                        nom_len_m: 400.0,
                        max_len_m: 400.0,
                        unit_len_m: 200.0,
                        n_units: 2,
                        continuous_gangway: false,
                    };
                }
            }
            if platform_len_m < 320.0 {
                FleetSpec {
                    min_len_m: 200.0,
                    nom_len_m: 200.0,
                    max_len_m: 205.0,
                    unit_len_m: 200.0,
                    n_units: 1,
                    continuous_gangway: true,
                }
            } else {
                FleetSpec {
                    min_len_m: 200.0,
                    nom_len_m: 346.0,
                    max_len_m: 374.0,
                    unit_len_m: 346.0,
                    n_units: 1,
                    continuous_gangway: true,
                }
            }
        }
        "IC" | "EC" => {
            // IC2 5-car + BR 147 = 153.4 m (e.g., IC87), conventional IC up to ~264 m.
            FleetSpec {
                min_len_m: 153.4,
                nom_len_m: 153.4,
                max_len_m: if platform_len_m >= 280.0 {
                    264.0
                } else {
                    153.4
                },
                unit_len_m: 153.4,
                n_units: 1,
                continuous_gangway: true,
            }
        }
        "NJ" | "EN" | "TGV" | "THA" | "EST" | "ES" | "FLX" | "RJX" | "RJ" | "WB" | "IRX" | "FV" => {
            FleetSpec {
                min_len_m: 200.0,
                nom_len_m: 264.0,
                max_len_m: 400.0_f64.min(platform_len_m.max(200.0)),
                unit_len_m: 200.0,
                n_units: 1,
                continuous_gangway: true,
            }
        }
        "S" => {
            if has_coupled_wing && platform_len_m >= 200.0 {
                FleetSpec {
                    min_len_m: 68.0,
                    nom_len_m: 136.0,
                    max_len_m: 204.0_f64.min(platform_len_m),
                    unit_len_m: 68.0,
                    n_units: 2,
                    continuous_gangway: false,
                }
            } else if platform_len_m >= 200.0 {
                FleetSpec {
                    min_len_m: 68.0,
                    nom_len_m: 136.0,
                    max_len_m: 204.0_f64.min(platform_len_m),
                    unit_len_m: 136.0,
                    n_units: 1,
                    continuous_gangway: true,
                }
            } else {
                FleetSpec {
                    min_len_m: 68.0,
                    nom_len_m: 68.0,
                    max_len_m: 68.0,
                    unit_len_m: 68.0,
                    n_units: 1,
                    continuous_gangway: true,
                }
            }
        }
        _ => {
            // Regional rail (RE / RB / MEX / IRE): BR 442 (72.3m / 144.6m coupled),
            // BR 429.1 (90.8m), BR 463 (69.9m), BR 425 (67.5m).
            if has_coupled_wing {
                FleetSpec {
                    min_len_m: 135.0,
                    nom_len_m: 144.6,
                    max_len_m: 144.6,
                    unit_len_m: 72.3,
                    n_units: 2,
                    continuous_gangway: false,
                }
            } else {
                FleetSpec {
                    min_len_m: 67.5,
                    nom_len_m: 72.3,
                    max_len_m: 90.8,
                    unit_len_m: 72.3,
                    n_units: 1,
                    continuous_gangway: true,
                }
            }
        }
    }
}

/// Forward geographic bearing in degrees `[0.0, 360.0)` from `(lat1, lon1)` to `(lat2, lon2)`.
fn forward_bearing_deg(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> Option<f64> {
    if haversine_m(lat1, lon1, lat2, lon2) < 10.0 {
        return None;
    }
    let phi1 = lat1.to_radians();
    let phi2 = lat2.to_radians();
    let dlam = (lon2 - lon1).to_radians();
    let y = dlam.sin() * phi2.cos();
    let x = phi1.cos() * phi2.sin() - phi1.sin() * phi2.cos() * dlam.cos();
    let deg = y.atan2(x).to_degrees().rem_euclid(360.0);
    deg.is_finite().then_some(deg)
}

fn resolve_approach_travel_sign(
    view: &dyn TimetableView,
    trip_idx: u32,
    alight_pos: usize,
    axis_bearing_deg: Option<f64>,
) -> Option<f64> {
    let axis = axis_bearing_deg?;
    let (lat_a, lon_a) = view.trip_stop_coords(trip_idx, alight_pos)?;
    let mut chosen_prev: Option<(f64, f64)> = None;
    for p in (0..alight_pos).rev() {
        if let Some((lat_p, lon_p)) = view.trip_stop_coords(trip_idx, p) {
            let d = haversine_m(lat_p, lon_p, lat_a, lon_a);
            if d > 500.0 {
                chosen_prev = Some((lat_p, lon_p));
                break;
            }
            if chosen_prev.is_none() && d > 50.0 {
                chosen_prev = Some((lat_p, lon_p));
            }
        }
    }
    let (lat_p, lon_p) = chosen_prev?;
    let approach = forward_bearing_deg(lat_p, lon_p, lat_a, lon_a)?;
    let cos_delta = (approach - axis).to_radians().cos();
    if cos_delta.abs() >= 0.35 {
        Some(if cos_delta > 0.0 { 1.0 } else { -1.0 })
    } else {
        None
    }
}

fn resolve_departure_travel_sign(
    view: &dyn TimetableView,
    trip_idx: u32,
    board_pos: usize,
    total_stops: usize,
    axis_bearing_deg: Option<f64>,
) -> Option<f64> {
    let axis = axis_bearing_deg?;
    let (lat_b, lon_b) = view.trip_stop_coords(trip_idx, board_pos)?;
    let mut chosen_next: Option<(f64, f64)> = None;
    for p in (board_pos + 1)..total_stops {
        if let Some((lat_n, lon_n)) = view.trip_stop_coords(trip_idx, p) {
            let d = haversine_m(lat_b, lon_b, lat_n, lon_n);
            if d > 500.0 {
                chosen_next = Some((lat_n, lon_n));
                break;
            }
            if chosen_next.is_none() && d > 50.0 {
                chosen_next = Some((lat_n, lon_n));
            }
        }
    }
    let (lat_n, lon_n) = chosen_next?;
    let dep_bearing = forward_bearing_deg(lat_b, lon_b, lat_n, lon_n)?;
    let cos_delta = (dep_bearing - axis).to_radians().cos();
    if cos_delta.abs() >= 0.35 {
        Some(if cos_delta > 0.0 { 1.0 } else { -1.0 })
    } else {
        None
    }
}

/// Ril 301 `Ne 5` stopping rule: locates `s_front` along `[0, L]` for `travel_sign`
/// and `train_len_m`.
pub fn resolve_ne5_s_front(track: &TrackLayout, travel_sign: f64, train_len_m: f64) -> f64 {
    let l = track.length_m;
    let inc = travel_sign > 0.0;
    if track.is_stub_end {
        let bs = track.buffer_stop_s_m.unwrap_or(if inc { l } else { 0.0 });
        let arriving_into_buffer = (bs < 0.5 * l && !inc) || (bs >= 0.5 * l && inc);
        if arriving_into_buffer {
            let best_board = track
                .ne5_boards
                .iter()
                .filter(|b| b.toward_increasing_s == inc && b.caption_m.is_none())
                .min_by(|a, b| (a.s_m - bs).abs().total_cmp(&(b.s_m - bs).abs()));
            return best_board.map_or(bs, |b| b.s_m).clamp(0.0, l);
        }
        // Departing away from buffer stop: follow length-captioned `Ne 5` boards.
    }

    let dir_boards: Vec<&Ne5Board> = track
        .ne5_boards
        .iter()
        .filter(|b| b.toward_increasing_s == inc)
        .collect();
    // Smallest caption_m >= train_len_m
    if let Some(captioned) = dir_boards
        .iter()
        .filter_map(|b| b.caption_m.map(|c| (c, b.s_m)))
        .filter(|&(c, _)| f64::from(c) >= train_len_m - 1.0)
        .min_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)))
    {
        return captioned.1.clamp(0.0, l);
    }
    // Fallback: uncaptioned H board (`caption_m: None`) furthest in travel direction
    if let Some(uncap) = dir_boards
        .iter()
        .filter(|b| b.caption_m.is_none())
        .max_by(|a, b| {
            if inc {
                a.s_m.total_cmp(&b.s_m)
            } else {
                b.s_m.total_cmp(&a.s_m)
            }
        })
    {
        return uncap.s_m.clamp(0.0, l);
    }
    if inc {
        (l - 5.0).max(0.0)
    } else {
        5.0_f64.min(l)
    }
}

/// Sign-consistent 1D coordinate formula:
/// `s(u) = clamp(s_front - travel_sign * u * L_train, 0.0, L)`.
#[inline]
pub fn platform_s_for_u(
    s_front: f64,
    travel_sign: f64,
    u_alight: f64,
    train_len_m: f64,
    platform_len_m: f64,
) -> f64 {
    (s_front - travel_sign * u_alight * train_len_m).clamp(0.0, platform_len_m)
}

fn select_relevant_portals<'a>(
    track: &'a TrackLayout,
    next_zone: Option<&str>,
    next_track: Option<&str>,
) -> Vec<(&'a ExitPortal, f64)> {
    if track.portals.is_empty() {
        return Vec::new();
    }
    if let Some(nt) = next_track
        && !nt.is_empty()
    {
        let matched: Vec<(&ExitPortal, f64)> = track
            .portals
            .iter()
            .filter(|p| {
                p.connects_tracks
                    .iter()
                    .any(|t| normalize_platform_base(t) == nt)
            })
            .map(|p| (p, p.weight.max(0.01)))
            .collect();
        if !matched.is_empty() {
            return matched;
        }
    }
    if let Some(nz) = next_zone {
        let nz_low = nz.trim().to_ascii_lowercase();
        let matched: Vec<(&ExitPortal, f64)> = track
            .portals
            .iter()
            .filter(|p| {
                p.connects_zones
                    .iter()
                    .any(|z| z.trim().to_ascii_lowercase() == nz_low)
            })
            .map(|p| (p, p.weight.max(0.01)))
            .collect();
        if !matched.is_empty() {
            return matched;
        }
    }
    track
        .portals
        .iter()
        .map(|p| (p, p.weight.max(0.01)))
        .collect()
}

fn is_central_portal_symmetric(track: &TrackLayout, portals: &[(&ExitPortal, f64)]) -> bool {
    if portals.is_empty() {
        return false;
    }
    let w_sum: f64 = portals.iter().map(|(_, w)| *w).sum();
    if w_sum <= 1e-9 {
        return false;
    }
    let centroid = portals.iter().map(|(p, w)| p.s_m * *w).sum::<f64>() / w_sum;
    (centroid - 0.5 * track.length_m).abs() <= 0.15 * track.length_m
}

fn walk_speed_mps_for_pace(pace: WalkPace) -> f64 {
    match pace {
        WalkPace::Fast => 1.0 / 0.70,
        WalkPace::Normal => 1.0,
        WalkPace::Relaxed3 => 0.85,
        WalkPace::Relaxed5 => 0.75,
    }
}

fn find_leg_stop_positions(
    stop_times: &[ViewStopTime],
    leg: &CandidateTransitLeg,
) -> Option<(usize, usize)> {
    let bp = stop_times
        .iter()
        .position(|st| st.stop == leg.board_stop_idx && st.seq == leg.board_seq)
        .or_else(|| {
            stop_times
                .iter()
                .position(|st| st.stop == leg.board_stop_idx)
        })?;
    let ap = stop_times
        .iter()
        .enumerate()
        .skip(bp + 1)
        .find(|(_, st)| st.stop == leg.alight_stop_idx && st.seq == leg.alight_seq)
        .map(|(i, _)| i)
        .or_else(|| {
            stop_times
                .iter()
                .enumerate()
                .skip(bp + 1)
                .find(|(_, st)| st.stop == leg.alight_stop_idx)
                .map(|(i, _)| i)
        })?;
    Some((bp, ap))
}

fn format_sector_range(sectors: &[SectorSpan], s_lo: f64, s_hi: f64) -> Option<String> {
    if sectors.is_empty() {
        return None;
    }
    let (a, b) = if s_lo <= s_hi {
        (s_lo, s_hi)
    } else {
        (s_hi, s_lo)
    };
    let hits: Vec<&str> = sectors
        .iter()
        .filter(|sec| sec.s_end_m >= a && sec.s_start_m <= b)
        .map(|sec| sec.label.as_str())
        .collect();
    match (hits.first(), hits.last()) {
        (Some(&first), Some(&last)) if first == last => Some(first.to_string()),
        (Some(&first), Some(&last)) => Some(format!("{first}–{last}")),
        _ => None,
    }
}

fn format_coach_range(coaches: &[CoachSpan], s_lo: f64, s_hi: f64) -> Option<String> {
    if coaches.is_empty() {
        return None;
    }
    let (a, b) = if s_lo <= s_hi {
        (s_lo, s_hi)
    } else {
        (s_hi, s_lo)
    };
    let hits: Vec<&str> = coaches
        .iter()
        .filter(|c| c.s_end_m >= a && c.s_start_m <= b)
        .map(|c| c.label.as_str())
        .collect();
    match (hits.first(), hits.last()) {
        (Some(&first), Some(&last)) if first == last => Some(first.to_string()),
        (Some(&first), Some(&last)) => Some(format!("{first}–{last}")),
        _ => None,
    }
}

fn scale_track_layout_to_length(track: &TrackLayout, target_len_m: f64) -> TrackLayout {
    let orig_len = track.length_m;
    if !orig_len.is_finite() || orig_len <= 0.0 || (orig_len - target_len_m).abs() < 1e-6 {
        return track.clone();
    }
    let scale = target_len_m / orig_len;
    let mut out = track.clone();
    out.length_m = target_len_m;
    out.buffer_stop_s_m = out
        .buffer_stop_s_m
        .map(|s| (s * scale).clamp(0.0, target_len_m));
    for p in &mut out.portals {
        p.s_m = (p.s_m * scale).clamp(0.0, target_len_m);
    }
    for n in &mut out.ne5_boards {
        n.s_m = (n.s_m * scale).clamp(0.0, target_len_m);
    }
    for sec in &mut out.sectors {
        sec.s_start_m = (sec.s_start_m * scale).clamp(0.0, target_len_m);
        sec.s_end_m = (sec.s_end_m * scale).clamp(sec.s_start_m, target_len_m);
    }
    out
}

fn resolve_formation_anchor(
    fm: &TrainFormation,
    trk: &TrackLayout,
    fallback_t_sign: f64,
    len_m: f64,
) -> Option<(f64, f64)> {
    let l_trk = trk.length_m;
    match fm.front_is_s0 {
        Some(true) => {
            let s_front = fm
                .coaches
                .iter()
                .map(|c| c.s_start_m)
                .filter(|s| s.is_finite() && *s >= 0.0 && *s <= l_trk)
                .fold(f64::INFINITY, f64::min);
            let s_front = if s_front.is_finite() { s_front } else { 0.0 };
            // front at s_front, back at s_front + len_m => eff_sign = -1.0 in s_front - eff_sign * u * len_m
            Some((s_front, -1.0))
        }
        Some(false) => {
            let coach_max = fm
                .coaches
                .iter()
                .map(|c| c.s_end_m)
                .filter(|s| s.is_finite() && *s >= 0.0 && *s <= l_trk)
                .fold(f64::NEG_INFINITY, f64::max);
            let s_front = if coach_max.is_finite() {
                coach_max
            } else {
                resolve_ne5_s_front(trk, 1.0, len_m).max(len_m.min(l_trk))
            };
            // front at s_front, back at s_front - len_m => eff_sign = +1.0
            Some((s_front, 1.0))
        }
        None => Some((
            resolve_ne5_s_front(trk, fallback_t_sign, len_m),
            fallback_t_sign,
        )),
    }
}

/// Computes boarding guidance (or abstention / `portion_warning`) for one leg
/// of a candidate/scored itinerary.
pub fn compute_leg_boarding_advice(
    view: &dyn TimetableView,
    layout_index: &PlatformLayoutIndex,
    formation_provider: &dyn FormationProvider,
    leg: &CandidateTransitLeg,
    next_leg: Option<&CandidateTransitLeg>,
    walk_pace: WalkPace,
) -> LegBoardingAdvice {
    // 1. Immediate abstentions: canceled/skipped (this or next leg), stay-seated onward, or non-rail.
    if leg.rt_state.is_unavailable()
        || next_leg.is_some_and(|n| n.rt_state.is_unavailable() || n.is_stay_seated_from_prev)
        || is_non_rail_service_class(&leg.service_class)
    {
        return LegBoardingAdvice::default();
    }

    let stop_times = view.trip_stop_times(leg.trip_idx);
    let Some((board_pos, alight_pos)) = find_leg_stop_positions(&stop_times, leg) else {
        return LegBoardingAdvice::default();
    };
    let service_date = view
        .trip_service_date(leg.trip_idx)
        .unwrap_or_else(|| ServiceDate::from_epoch_utc(leg.sched_dep.get()));

    // 2. Check Tier A live formation at alighting stop and boarding stop.
    let juid = view.trip_juid(leg.trip_idx);
    let alight_formation_opt = formation_provider.formation_for_trip(
        juid.as_ref(),
        leg.trip_idx,
        Some(service_date),
        leg.alight_stop.as_str(),
    );
    let board_formation_opt = formation_provider.formation_for_trip(
        juid.as_ref(),
        leg.trip_idx,
        Some(service_date),
        leg.board_stop.as_str(),
    );
    let formation_opt = alight_formation_opt
        .as_ref()
        .or(board_formation_opt.as_ref());

    // 3. *Flügelzug* coupling & split/join detection (static + implicit + live RT).
    let explicit_couplings = view.trip_couplings(leg.trip_idx);
    let implicit_couplings = detect_implicit_wing_couplings(view, leg.trip_idx);
    let rt_hints = view.trip_rt_coupling_hints(leg.trip_idx);

    let mut split_warning_stop: Option<String> = None;
    let mut has_coupled_wing = false;

    for c in &explicit_couplings {
        if let Some(pos) = stop_times.iter().position(|st| st.stop == c.at_stop) {
            match c.kind {
                ViewCouplingKind::Split if pos > board_pos && pos < alight_pos => {
                    split_warning_stop = Some(view.stop_name(c.at_stop).to_string());
                }
                ViewCouplingKind::Join if pos <= board_pos => {
                    has_coupled_wing = true;
                }
                _ => {}
            }
        }
    }
    for ic in &implicit_couplings {
        match ic.kind {
            ViewCouplingKind::Split if ic.at_pos > board_pos && ic.at_pos < alight_pos => {
                split_warning_stop = Some(view.stop_name(ic.at_stop).to_string());
            }
            ViewCouplingKind::Join if ic.at_pos <= board_pos => {
                has_coupled_wing = true;
            }
            _ => {}
        }
    }
    for h in &rt_hints {
        if matches!(
            h.kind,
            RtCouplingKind::TravelsWith | RtCouplingKind::ContinuationFor
        ) {
            has_coupled_wing = true;
            if let Some(sep_eva) = h.separation_eva.as_deref().and_then(normalize_eva_ref) {
                for pos in (board_pos + 1)..alight_pos {
                    if let Some(st) = stop_times.get(pos) {
                        let s_eva = view
                            .stop_global_ref(st.stop)
                            .and_then(normalize_eva_ref)
                            .or_else(|| {
                                view.stop_id(st.stop)
                                    .and_then(|id| normalize_eva_ref(id.as_str()))
                            })
                            .or_else(|| {
                                let (lk, _, _, _) = layout_index.resolve_stop_event_lookup(
                                    view,
                                    Some(leg.trip_idx),
                                    Some(pos),
                                    st.stop,
                                    Some(service_date),
                                );
                                match lk {
                                    TrackLookup::Exact { station, .. }
                                    | TrackLookup::StationWithoutTrack { station } => {
                                        station.eva.as_deref().and_then(normalize_eva_ref)
                                    }
                                    TrackLookup::Expired | TrackLookup::NotFound => None,
                                }
                            });
                        if s_eva.as_deref() == Some(sep_eva.as_str()) {
                            split_warning_stop = Some(view.stop_name(st.stop).to_string());
                            break;
                        }
                    }
                }
            }
        }
    }

    // If a mid-route split happens on the passenger's ridden segment and unit order
    // is unknown (no Tier A formation), abstain on bucket and emit `portion_warning`.
    if let Some(split_name) = split_warning_stop
        && formation_opt.is_none()
    {
        let dest_label = view
            .trip_headsign(leg.trip_idx)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                stop_times
                    .last()
                    .map(|st| view.stop_name(st.stop).to_string())
                    .unwrap_or_else(|| leg.alight_stop_name.clone())
            });
        return LegBoardingAdvice {
            boarding_suggestion: None,
            portion_warning: Some(format!(
                "Train splits at {split_name}; board the section signed for {dest_label}"
            )),
        };
    }

    // 4. Resolve alighting station & track in `PlatformLayoutIndex`.
    let (lookup, ifopt_pref, alight_level, _) = layout_index.resolve_stop_event_lookup(
        view,
        Some(leg.trip_idx),
        Some(alight_pos),
        leg.alight_stop_idx,
        Some(service_date),
    );
    let (station, track_owned, is_tier_c_prior) = match lookup {
        TrackLookup::Exact { station, track } => {
            (station, track.clone(), track.ne5_boards.is_empty())
        }
        TrackLookup::StationWithoutTrack { station } => {
            let eff_lvl = level_to_str(alight_level, &leg.alight_stop_name);
            let candidates: Vec<&TrackLayout> = station
                .tracks
                .iter()
                .filter(|tr| {
                    tr.level.eq_ignore_ascii_case(eff_lvl)
                        && ValidityWindow::parse(
                            tr.valid_from.as_deref(),
                            tr.valid_until.as_deref(),
                        )
                        .is_ok_and(|w| w.contains(Some(service_date)))
                        && match ifopt_pref.as_deref() {
                            Some(pref) if !tr.ifopt_prefixes.is_empty() => tr
                                .ifopt_prefixes
                                .iter()
                                .filter_map(|p| ifopt_station_prefix(p))
                                .any(|p| p == pref),
                            _ => true,
                        }
                })
                .collect();
            let Some(first) = candidates.first().copied() else {
                return LegBoardingAdvice::default();
            };
            if !candidates
                .iter()
                .all(|t| t.is_stub_end == first.is_stub_end)
            {
                return LegBoardingAdvice::default();
            }
            let mut lens: Vec<f64> = candidates.iter().map(|t| t.length_m).collect();
            lens.sort_by(f64::total_cmp);
            let med = lens.get(lens.len() / 2).copied().unwrap_or(first.length_m);
            let rep = candidates
                .iter()
                .copied()
                .min_by(|a, b| {
                    (a.length_m - med)
                        .abs()
                        .total_cmp(&(b.length_m - med).abs())
                })
                .unwrap_or(first);
            let synth = scale_track_layout_to_length(rep, med);
            (station, synth, true)
        }
        TrackLookup::Expired | TrackLookup::NotFound => return LegBoardingAdvice::default(),
    };

    // Next-leg transfer metadata (if transferring).
    let (next_zone, next_track) = if let Some(nl) = next_leg {
        if nl.transfer_is_same_platform {
            // Same-platform transfers do not use exit portals; abstain unless
            // huge Kopfbahnhof length difference applies.
            return LegBoardingAdvice::default();
        }
        let nl_stops = view.trip_stop_times(nl.trip_idx);
        let nl_bp = find_leg_stop_positions(&nl_stops, nl)
            .map(|(bp, _)| bp)
            .unwrap_or(0);
        let nl_live_ifopt = view.platform_ifopt_at(nl.trip_idx, nl_bp);
        let nl_live_trk = view.track_at(nl.trip_idx, nl_bp);
        let nl_plat = nl_live_ifopt
            .as_deref()
            .or(nl_live_trk.as_deref())
            .or_else(|| view.stop_platform_code(nl.board_stop_idx));
        let nz = crate::hub_transfers::detect_station_zone_with_platform(
            view.stop_name(nl.board_stop_idx),
            view.stop_level(nl.board_stop_idx),
            nl_plat,
        );
        let nt = track_code_for_stop_pos(view, nl.trip_idx, nl_bp, nl.board_stop_idx);
        (Some(nz), (!nt.is_empty()).then_some(nt))
    } else {
        (None, None)
    };

    let portals = select_relevant_portals(&track_owned, next_zone, next_track.as_deref());
    if portals.is_empty() {
        return LegBoardingAdvice::default();
    }

    // 5. Reversal parity along strictly intermediate stops `(board_pos + 1)..alight_pos`.
    let reversals = count_segment_reversals(
        view,
        layout_index,
        leg.trip_idx,
        board_pos,
        alight_pos,
        Some(service_date),
    );
    let odd_reversals = reversals % 2 == 1;

    // 6. Resolve travel_sign distribution at `alight_stop` (including central-portal exemption).
    let formation_ref = alight_formation_opt
        .as_ref()
        .or(board_formation_opt.as_ref())
        .map(LicensedFormation::as_formation);
    let alight_fm_ref = alight_formation_opt
        .as_ref()
        .map(LicensedFormation::as_formation);
    let central_symmetric = is_central_portal_symmetric(&track_owned, &portals);
    let (sign_dist, sign_ambiguous): (Vec<(f64, f64)>, bool) = if alight_fm_ref
        .and_then(|fm| fm.front_is_s0)
        .is_some()
    {
        (vec![(1.0, 1.0)], false)
    } else if track_owned.is_stub_end {
        let bs = track_owned.buffer_stop_s_m.unwrap_or(0.0);
        let sign = if bs < 0.5 * track_owned.length_m {
            -1.0
        } else {
            1.0
        };
        (vec![(sign, 1.0)], false)
    } else if let Some(sign) =
        resolve_approach_travel_sign(view, leg.trip_idx, alight_pos, track_owned.axis_bearing_deg)
    {
        (vec![(sign, 1.0)], false)
    } else if central_symmetric {
        (vec![(1.0, 0.5), (-1.0, 0.5)], true)
    } else {
        // Asymmetric through-track with unknown approach direction: abstain cleanly.
        return LegBoardingAdvice::default();
    };

    // 7. Determine Tier, Consist length distribution, and UnitTopology.
    let tier = if formation_ref.is_some() {
        BoardingTier::TierA
    } else if !is_tier_c_prior {
        BoardingTier::TierB
    } else {
        BoardingTier::TierC
    };

    let fleet = infer_fleet_spec(
        &leg.service_class,
        &leg.line_name,
        has_coupled_wing,
        track_owned.length_m,
    );

    let (len_dist, unit_topology): (Vec<(f64, f64)>, UnitTopology) = if let Some(fm) = formation_ref
    {
        let l = fm.train_length_m.clamp(20.0, track_owned.length_m);
        (vec![(l, 1.0)], UnitTopology::ContinuousGangway)
    } else {
        let lo = fleet.min_len_m.min(track_owned.length_m);
        let nom = fleet.nom_len_m.min(track_owned.length_m);
        let hi = fleet.max_len_m.min(track_owned.length_m);
        let dist = if (hi - lo).abs() < 1.0 {
            vec![(nom, 1.0)]
        } else {
            vec![(lo, 0.25), (nom, 0.50), (hi, 0.25)]
        };
        let topo = if fleet.continuous_gangway || fleet.n_units <= 1 {
            UnitTopology::ContinuousGangway
        } else {
            UnitTopology::SeparateNonGangwayUnits {
                unit_len_m: fleet.unit_len_m,
                n_units: fleet.n_units,
                passenger_unit_index: None,
            }
        };
        (dist, topo)
    };

    // 8. Track swap uncertainty from `hub_platforms.json::p_swap_by_hub_cat`.
    let p_swap = layout_index.p_swap_for(station, &leg.service_class);
    let sibling_tracks: Vec<&TrackLayout> = if p_swap > 0.0 {
        let eff_lvl = track_owned.level.as_str();
        station
            .tracks
            .iter()
            .filter(|tr| {
                tr.track != track_owned.track
                    && tr.level.eq_ignore_ascii_case(eff_lvl)
                    && !tr.portals.is_empty()
                    && ValidityWindow::parse(tr.valid_from.as_deref(), tr.valid_until.as_deref())
                        .is_ok_and(|w| w.contains(Some(service_date)))
            })
            .collect()
    } else {
        Vec::new()
    };

    let track_scenarios: Vec<(&TrackLayout, f64)> = if sibling_tracks.is_empty() || p_swap <= 0.0 {
        vec![(&track_owned, 1.0)]
    } else {
        let per_sib = p_swap / (sibling_tracks.len() as f64);
        let mut sc = Vec::with_capacity(1 + sibling_tracks.len());
        sc.push((&track_owned, 1.0 - p_swap));
        for sib in sibling_tracks {
            sc.push((sib, per_sib));
        }
        sc
    };

    // 9. Probabilistic 21-point grid optimizer over `u_board in [0.0, 1.0]`.
    let eval_walk_for_u = |u_board: f64| -> f64 {
        let mut total = 0.0;
        for &(trk, w_trk) in &track_scenarios {
            let trk_portals = select_relevant_portals(trk, next_zone, next_track.as_deref());
            let w_p_sum: f64 = trk_portals.iter().map(|(_, w)| *w).sum();
            if w_p_sum <= 1e-9 {
                continue;
            }
            for &(len_m, w_len) in &len_dist {
                for &(t_sign, w_sign) in &sign_dist {
                    let (s_front, eff_sign) = if let Some(fm) = alight_fm_ref {
                        resolve_formation_anchor(fm, trk, t_sign, len_m)
                            .unwrap_or_else(|| (resolve_ne5_s_front(trk, t_sign, len_m), t_sign))
                    } else {
                        (resolve_ne5_s_front(trk, t_sign, len_m), t_sign)
                    };
                    let u_alight_choices: Vec<(f64, f64)> = match &unit_topology {
                        UnitTopology::ContinuousGangway => {
                            let ua = if odd_reversals {
                                1.0 - u_board
                            } else {
                                u_board
                            };
                            vec![(ua, 1.0)]
                        }
                        UnitTopology::SeparateNonGangwayUnits {
                            n_units,
                            passenger_unit_index,
                            ..
                        } => {
                            let n = (*n_units).max(1);
                            if let Some(k) = passenger_unit_index {
                                let k = (*k).min(n - 1);
                                let u_train = (f64::from(k) + u_board) / f64::from(n);
                                let ua = if odd_reversals {
                                    1.0 - u_train
                                } else {
                                    u_train
                                };
                                vec![(ua, 1.0)]
                            } else {
                                let w_u = 1.0 / f64::from(n);
                                (0..n)
                                    .map(|k| {
                                        let u_train = (f64::from(k) + u_board) / f64::from(n);
                                        let ua = if odd_reversals {
                                            1.0 - u_train
                                        } else {
                                            u_train
                                        };
                                        (ua, w_u)
                                    })
                                    .collect()
                            }
                        }
                    };
                    for &(ua, w_unit) in &u_alight_choices {
                        let s_pos = platform_s_for_u(s_front, eff_sign, ua, len_m, trk.length_m);
                        let mut d_portals = 0.0;
                        for &(portal, wp) in &trk_portals {
                            d_portals += (wp / w_p_sum) * (s_pos - portal.s_m).abs();
                        }
                        total += w_trk * w_len * w_sign * w_unit * d_portals;
                    }
                }
            }
        }
        total
    };

    let mut best_u = 0.5_f64;
    let mut best_d = f64::INFINITY;
    let mut worst_d = 0.0_f64;
    for gi in 0..=20 {
        let u = (gi as f64) / 20.0;
        let d = eval_walk_for_u(u);
        if d > worst_d {
            worst_d = d;
        }
        if d + 1e-6 < best_d
            || ((d - best_d).abs() <= 1e-6 && (u - 0.5).abs() < (best_u - 0.5).abs())
        {
            best_d = d;
            best_u = u;
        }
    }

    let savings_m_f64 = (worst_d - best_d).max(0.0);
    let estimated_savings_m = savings_m_f64.round() as u32;
    let speed = walk_speed_mps_for_pace(walk_pace);
    let raw_savings_sec = (savings_m_f64 / speed).round() as u32;
    let estimated_savings_sec = match next_leg {
        Some(next) if next.base_transfer_walk_before_sec > 0 => {
            let paced_walk_sec = crate::raptor::scale_intermediate_transfer_sec(
                next.base_transfer_walk_before_sec,
                walk_pace,
                1.0,
            );
            raw_savings_sec
                .min(next.base_transfer_walk_before_sec)
                .min(paced_walk_sec)
        }
        _ => raw_savings_sec,
    };

    if estimated_savings_m < 50 || estimated_savings_sec < 45 {
        return LegBoardingAdvice::default();
    }

    let bucket = if best_u <= 0.35 {
        BoardingBucket::Front
    } else if best_u < 0.65 {
        BoardingBucket::Middle
    } else {
        BoardingBucket::Back
    };

    // 10. Confidence calibration (Tier C capped <= 0.78).
    let raw_conf = match tier {
        BoardingTier::TierA => 0.94 * (1.0 - 0.4 * p_swap),
        BoardingTier::TierB => {
            if track_owned.is_stub_end {
                0.88 * (1.0 - 0.5 * p_swap)
            } else if sign_ambiguous {
                0.76 * (1.0 - 0.4 * p_swap)
            } else {
                0.82 * (1.0 - 0.5 * p_swap)
            }
        }
        BoardingTier::TierC => {
            let base = if track_owned.is_stub_end { 0.72 } else { 0.66 };
            (base * (1.0 - 0.3 * p_swap)).clamp(0.55, 0.78)
        }
    };
    let confidence = (raw_conf * 100.0).round() / 100.0;
    if confidence < 0.55 {
        return LegBoardingAdvice::default();
    }

    // 11. Compute verified boarding-side `sector_range` & Tier-A `coach_range` (never fabricated).
    let board_fm_ref = board_formation_opt
        .as_ref()
        .map(LicensedFormation::as_formation);
    let nom_len = formation_ref
        .map(|fm| fm.train_length_m.clamp(20.0, track_owned.length_m))
        .unwrap_or(fleet.nom_len_m);
    let half_band = 25.0;

    let (board_lookup, _, _, _) = layout_index.resolve_stop_event_lookup(
        view,
        Some(leg.trip_idx),
        Some(board_pos),
        leg.board_stop_idx,
        Some(service_date),
    );
    let board_track_opt = match board_lookup {
        TrackLookup::Exact { track, .. } => Some(track),
        _ => None,
    };

    let board_coords = board_track_opt.and_then(|b_trk| {
        let board_len = board_fm_ref
            .map(|fm| fm.train_length_m.clamp(20.0, b_trk.length_m))
            .unwrap_or_else(|| nom_len.min(b_trk.length_m));
        let (b_s_front, b_eff_sign) = if let Some(fm) = board_fm_ref
            && fm.front_is_s0.is_some()
        {
            resolve_formation_anchor(fm, b_trk, 1.0, board_len)?
        } else {
            let b_sign = if b_trk.is_stub_end {
                let bs = b_trk.buffer_stop_s_m.unwrap_or(0.0);
                if bs < 0.5 * b_trk.length_m { 1.0 } else { -1.0 }
            } else {
                resolve_departure_travel_sign(
                    view,
                    leg.trip_idx,
                    board_pos,
                    stop_times.len(),
                    b_trk.axis_bearing_deg,
                )?
            };
            (resolve_ne5_s_front(b_trk, b_sign, board_len), b_sign)
        };
        let b_center = platform_s_for_u(b_s_front, b_eff_sign, best_u, board_len, b_trk.length_m);
        let s_lo = (b_center - half_band).clamp(0.0, (b_trk.length_m - 2.0 * half_band).max(0.0));
        let s_hi = (s_lo + 2.0 * half_band).min(b_trk.length_m);
        Some((b_trk, s_lo, s_hi))
    });

    let sector_range = board_coords
        .and_then(|(b_trk, s_lo, s_hi)| {
            board_fm_ref
                .and_then(|fm| format_sector_range(&fm.sectors, s_lo, s_hi))
                .or_else(|| format_sector_range(&b_trk.sectors, s_lo, s_hi))
        })
        .or_else(|| {
            // If boarding track isn't in `PlatformLayoutIndex` but boarding Tier A formation
            // provides explicit `front_is_s0` + `sectors`, derive directly along the formation span.
            let fm = board_fm_ref?;
            if fm.sectors.is_empty() {
                return None;
            }
            let len = fm.train_length_m.max(20.0);
            let s_center = match fm.front_is_s0 {
                Some(true) => best_u * len,
                Some(false) => (1.0 - best_u) * len,
                None => return None,
            };
            let s_lo = (s_center - half_band).clamp(0.0, (len - 2.0 * half_band).max(0.0));
            let s_hi = (s_lo + 2.0 * half_band).min(len);
            format_sector_range(&fm.sectors, s_lo, s_hi)
        });

    let coach_range = if tier == BoardingTier::TierA {
        board_coords
            .and_then(|(_, s_lo, s_hi)| {
                board_fm_ref.and_then(|fm| format_coach_range(&fm.coaches, s_lo, s_hi))
            })
            .or_else(|| {
                let fm = alight_fm_ref.or(board_fm_ref)?;
                let ua_opt = if odd_reversals { 1.0 - best_u } else { best_u };
                let nom_sign = sign_dist[0].0;
                let (nom_s_front, eff_sign) =
                    resolve_formation_anchor(fm, &track_owned, nom_sign, nom_len).unwrap_or_else(
                        || {
                            (
                                resolve_ne5_s_front(&track_owned, nom_sign, nom_len),
                                nom_sign,
                            )
                        },
                    );
                let s_center =
                    platform_s_for_u(nom_s_front, eff_sign, ua_opt, nom_len, track_owned.length_m);
                let s_lo = (s_center - half_band)
                    .clamp(0.0, (track_owned.length_m - 2.0 * half_band).max(0.0));
                let s_hi = (s_lo + 2.0 * half_band).min(track_owned.length_m);
                format_coach_range(&fm.coaches, s_lo, s_hi)
            })
    } else {
        None
    };

    // 12. Concise user-facing rationale & portion note.
    let valid_until = track_owned
        .valid_until
        .clone()
        .or_else(|| station.valid_until.clone());
    let portion_note = match &unit_topology {
        UnitTopology::SeparateNonGangwayUnits {
            unit_len_m,
            n_units,
            passenger_unit_index: None,
        } if *n_units >= 2 => Some(format!(
            "Coupled {n_units}-unit train (~{} m each, no cross-unit walk); board the {} of your unit",
            unit_len_m.round() as u32,
            match bucket {
                BoardingBucket::Front => "front",
                BoardingBucket::Middle => "middle",
                BoardingBucket::Back => "back",
            }
        )),
        _ => None,
    };

    let portal_label = portals
        .first()
        .map(|(p, _)| match p.kind {
            PortalKind::ConcourseHead => "head concourse",
            PortalKind::Underpass => "central underpass",
            PortalKind::Overpass => "overpass",
            PortalKind::Stairs => "stairs",
            PortalKind::Escalator => "escalator",
            PortalKind::Elevator => "elevator",
            PortalKind::Ramp => "ramp",
            PortalKind::LevelExit => "exit",
        })
        .unwrap_or("exit");

    let rationale = if track_owned.is_stub_end {
        if odd_reversals {
            format!(
                "{} is a terminus station ({portal_label} at buffer stop); train reverses once en route",
                station.name
            )
        } else {
            format!(
                "{} is a terminus station ({portal_label} at buffer stop)",
                station.name
            )
        }
    } else if central_symmetric {
        if next_leg.is_some() {
            format!(
                "{} transfer {portal_label} is centrally positioned along the platform",
                station.name
            )
        } else {
            format!(
                "{} {portal_label} is centrally positioned along the platform",
                station.name
            )
        }
    } else {
        format!("Shortest walk to {} {portal_label}", station.name)
    };

    LegBoardingAdvice {
        boarding_suggestion: Some(BoardingPositionSuggestion {
            bucket,
            sector_range,
            coach_range,
            estimated_savings_m,
            estimated_savings_sec,
            tier,
            confidence,
            rationale,
            valid_until,
            portion_note,
        }),
        portion_warning: None,
    }
}

/// Evaluates [`compute_leg_boarding_advice`] across all legs of an itinerary.
///
/// If any leg in the itinerary is canceled/skipped, suppresses advice across
/// the entire itinerary so onward legs never receive stale boarding tips.
pub fn compute_itinerary_boarding_advice(
    ctx: &BoardingScoringContext<'_>,
    legs: &[CandidateTransitLeg],
    walk_pace: WalkPace,
) -> Vec<LegBoardingAdvice> {
    if legs.iter().any(|l| l.rt_state.is_unavailable()) {
        return vec![LegBoardingAdvice::default(); legs.len()];
    }
    legs.iter()
        .enumerate()
        .map(|(i, leg)| {
            compute_leg_boarding_advice(
                ctx.view,
                ctx.platform_layouts,
                ctx.formation_provider,
                leg,
                legs.get(i + 1),
                walk_pace,
            )
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use chrono::NaiveDate;
    use rtr_core::{
        AgencyId, ClusterEpoch, FeedId, JourneyUidKey, JourneyUidV2, LegKind, OperatorUid,
        RealtimeState, RouteId, SchedEpoch, StopId, TransitRunKey, TripId, TzId,
    };
    use rtr_timetable::{
        LocationKind, RawCoupling, RawLine, RawStop, RawTrip, RtOverlay, StopTime,
        TimetableBuilder, TransferPolicy,
    };

    use crate::rtr_timetable_adapter::TimetableRtView;

    fn load_repo_layouts() -> PlatformLayoutIndex {
        let raw = include_str!("../../../data/platform_layouts.json");
        let cfg = PlatformLayoutsConfig::from_json_str(raw).unwrap();
        let p_swap_raw = include_str!("../../../data/hub_platforms.json");
        let p_swap = PlatformLayoutIndex::parse_hub_platforms_p_swap(p_swap_raw).unwrap();
        PlatformLayoutIndex::compile(cfg).with_p_swap(p_swap)
    }

    fn mk_leg_from_tt(
        tt: &rtr_timetable::Timetable,
        trip_id: &str,
        date: NaiveDate,
        board_pos: usize,
        alight_pos: usize,
        is_same_platform: bool,
    ) -> CandidateTransitLeg {
        let tidx = tt.trip_idx(&TripId::new(trip_id).unwrap(), date).unwrap();
        let trip_idx = tidx.0;
        let t = tt.trip(tidx).unwrap();
        let line = tt.line(t.line).unwrap();
        let stops = tt.stops_of_trip(tidx);
        let sts = tt.stop_times_of_trip(tidx);
        let bs = stops[board_pos];
        let als = stops[alight_pos];
        let bst = sts[board_pos];
        let alst = sts[alight_pos];
        let b_stop = tt.stop(bs).unwrap();
        let a_stop = tt.stop(als).unwrap();
        let op = OperatorUid::from_parts(
            &FeedId::new("delfi").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let juid = JourneyUidV2::compute(&JourneyUidKey {
            operator_uid: op.clone(),
            service_class: line.service_class.clone(),
            line_token: line.short_name.clone(),
            origin_cluster: tt.cluster_id_of(bs).unwrap().clone(),
            dest_cluster: tt.cluster_id_of(als).unwrap().clone(),
            service_date: t.service_date.to_string(),
            disambig: t.gtfs_id.as_str().to_string(),
        })
        .unwrap();
        let rk = TransitRunKey::try_new(
            LegKind::Transit,
            op,
            juid,
            b_stop.id.clone(),
            a_stop.id.clone(),
            bst.dep,
        )
        .unwrap();
        CandidateTransitLeg {
            trip_idx,
            line_name: if line.is_long_distance {
                t.short_name.clone()
            } else {
                line.short_name.clone()
            },
            service_class: line.service_class.clone(),
            is_long_distance: line.is_long_distance,
            board_stop_idx: bs.0,
            alight_stop_idx: als.0,
            board_stop: b_stop.id.clone(),
            alight_stop: a_stop.id.clone(),
            board_stop_name: b_stop.name.clone(),
            alight_stop_name: a_stop.name.clone(),
            board_seq: bst.seq,
            alight_seq: alst.seq,
            sched_dep: bst.dep,
            sched_arr: alst.arr,
            rt_dep: None,
            rt_arr: None,
            dep_delay_sec: None,
            arr_delay_sec: None,
            rt_state: RealtimeState::Scheduled,
            track_changed: false,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: 0,
            base_transfer_walk_before_sec: 0,
            is_user_override: false,
            default_transfer_walk_before_sec: 0,
            transfer_is_same_platform: is_same_platform,
            transfer_is_same_island: false,
            transfer_distance_m: None,
            board_pos: None,
            alight_pos: None,
            run_key: rk,
        }
    }

    #[test]
    fn platform_layouts_json_validates_and_separates_stuttgart_surface_from_tief_and_hamburg() {
        let layouts = load_repo_layouts();
        assert!(layouts.stations().len() >= 37);

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                rtr_core::OpenLicense::CcBySa4,
                None,
                "h".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s_man = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08222:2417:0:4").unwrap(),
                name: "Mannheim Hbf".to_string(),
                lat: 49.4793,
                lon: 8.4689,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("4".to_string()),
                global_ref: Some("de:08222:2417:0:4".to_string()),
            })
            .unwrap();
        let s_str_surf = b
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
        let s_str_tief = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08111:6118:0:101").unwrap(),
                name: "Hauptbahnhof (tief)".to_string(),
                lat: 48.7858,
                lon: 9.1802,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Tief,
                platform_code: Some("101".to_string()),
                global_ref: Some("de:08111:6118:0:101".to_string()),
            })
            .unwrap();
        let s_ham = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:02000:10950:0:5").unwrap(),
                name: "Hamburg Hbf".to_string(),
                lat: 53.5530,
                lon: 10.0067,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("5".to_string()),
                global_ref: Some("de:02000:10950:0:5".to_string()),
            })
            .unwrap();
        let s_ulm = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08421:1001:0:1").unwrap(),
                name: "Ulm Hbf".to_string(),
                lat: 48.3994,
                lon: 9.9826,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("1".to_string()),
                global_ref: None,
            })
            .unwrap();
        let line_ice = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("l_ice").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ICE 11".to_string(),
                long_name: "ICE 11".to_string(),
                route_type: 101,
                service_class: "ICE".to_string(),
                is_long_distance: true,
            })
            .unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let st = |t: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(1_766_390_400 + t),
            dep: SchedEpoch::from_utc(1_766_390_400 + t),
            seq,
            pickup: true,
            drop_off: true,
        };
        // Trip 0 passes through Stuttgart surface -> 1 reversal between MAN and ULM
        b.add_trip(RawTrip {
            feed,
            line_key: line_ice,
            id: TripId::new("t_rev").unwrap(),
            service_date: date,
            short_name: "591".to_string(),
            headsign: "Ulm".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (s_man, st(0, 1)),
                (s_str_surf, st(2400, 2)),
                (s_ulm, st(5400, 3)),
            ],
        });
        // Trip 1 passes through Stuttgart (tief) and Hamburg Hbf -> 0 reversals
        b.add_trip(RawTrip {
            feed,
            line_key: line_ice,
            id: TripId::new("t_thru").unwrap(),
            service_date: date,
            short_name: "101".to_string(),
            headsign: "Ulm".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (s_man, st(0, 1)),
                (s_str_tief, st(2400, 2)),
                (s_ham, st(3600, 3)),
                (s_ulm, st(5400, 4)),
            ],
        });

        let tt = b.build().unwrap();
        let rt = RtOverlay::empty();
        let view = TimetableRtView::new(&tt, &rt);
        let d2026 = ServiceDate::from_display(&date);

        assert_eq!(
            count_segment_reversals(
                &view,
                &layouts,
                tt.trip_idx(&TripId::new("t_rev").unwrap(), date).unwrap().0,
                0,
                2,
                d2026
            ),
            1
        );
        assert_eq!(
            count_segment_reversals(
                &view,
                &layouts,
                tt.trip_idx(&TripId::new("t_rev").unwrap(), date).unwrap().0,
                0,
                1,
                d2026
            ),
            0
        );
        assert_eq!(
            count_segment_reversals(
                &view,
                &layouts,
                tt.trip_idx(&TripId::new("t_thru").unwrap(), date)
                    .unwrap()
                    .0,
                0,
                3,
                d2026
            ),
            0
        );
    }

    #[test]
    fn ne5_coordinate_formula_is_sign_consistent() {
        let layouts = load_repo_layouts();
        let stuttgart = layouts
            .stations()
            .iter()
            .find(|s| s.hub_key.as_deref() == Some("stuttgart hbf"))
            .unwrap();
        let gl15 = stuttgart.tracks.iter().find(|t| t.track == "15").unwrap();
        // Arriving into Stuttgart stub-end (buffer_stop_s_m = 0, travel_sign = -1):
        let s_front_arr = resolve_ne5_s_front(gl15, -1.0, 346.0);
        assert!((s_front_arr - 0.0).abs() < 1e-6);
        assert!(
            (platform_s_for_u(s_front_arr, -1.0, 0.0, 346.0, gl15.length_m) - 0.0).abs() < 1e-6
        );
        assert!(
            (platform_s_for_u(s_front_arr, -1.0, 1.0, 346.0, gl15.length_m) - 346.0).abs() < 1e-6
        );
        // Departing out of Stuttgart stub-end (travel_sign = +1):
        let s_front_dep = resolve_ne5_s_front(gl15, 1.0, 346.0);
        assert!((s_front_dep - 350.0).abs() < 1e-6);
        assert!(
            (platform_s_for_u(s_front_dep, 1.0, 0.0, 346.0, gl15.length_m) - 350.0).abs() < 1e-6
        );
        assert!((platform_s_for_u(s_front_dep, 1.0, 1.0, 346.0, gl15.length_m) - 4.0).abs() < 1e-6);
    }

    #[test]
    fn schifferstadt_mannheim_stuttgart_bondorf_corridor_suggestions_and_exemptions() {
        let layouts = load_repo_layouts();
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                rtr_core::OpenLicense::CcBySa4,
                None,
                "h".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mk_stop =
            |b: &mut TimetableBuilder, id: &str, name: &str, lat: f64, lon: f64, plat: &str| {
                b.add_stop(RawStop {
                    feed,
                    id: StopId::new(id).unwrap(),
                    name: name.to_string(),
                    lat,
                    lon,
                    kind: LocationKind::Platform,
                    parent_id: None,
                    tz: tz.clone(),
                    level: LevelTag::Surface,
                    platform_code: Some(plat.to_string()),
                    global_ref: Some(id.to_string()),
                })
                .unwrap()
            };
        // Note: SCH -> MAN has a curved-approach bearing intentionally ~90 deg off Mannheim's axis (131 deg)
        // to verify the symmetric central-portal exemption does NOT abstain!
        let s_sch = mk_stop(
            &mut b,
            "de:07338:3430:0:1",
            "Schifferstadt",
            49.386,
            8.374,
            "1",
        );
        let s_man_curved = mk_stop(
            &mut b,
            "de:08222:2417:0:9",
            "Mannheim Hbf",
            49.4793,
            8.4689,
            "9",
        );
        let s_man_4 = mk_stop(
            &mut b,
            "de:08222:2417:0:4",
            "Mannheim Hbf",
            49.4793,
            8.4689,
            "4",
        );
        let s_man_1 = mk_stop(
            &mut b,
            "de:08222:2417:0:1",
            "Mannheim Hbf",
            49.4793,
            8.4689,
            "1",
        );
        let s_str_15 = mk_stop(
            &mut b,
            "de:08111:6115:0:15",
            "Hauptbahnhof",
            48.7834,
            9.1802,
            "15",
        );
        let s_str_2 = mk_stop(
            &mut b,
            "de:08111:6115:0:2",
            "Hauptbahnhof",
            48.7834,
            9.1802,
            "2",
        );
        let s_bon = mk_stop(
            &mut b,
            "de:08115:4510:0:2",
            "Bondorf (b Herrenberg)",
            48.523,
            8.831,
            "2",
        );
        let s_eut = mk_stop(
            &mut b,
            "de:08237:100:0:1",
            "Eutingen im Gäu",
            48.478,
            8.753,
            "1",
        );
        let s_horb = mk_stop(&mut b, "de:08237:200:0:1", "Horb", 48.442, 8.693, "1");
        let s_freu = mk_stop(
            &mut b,
            "de:08237:300:0:1",
            "Freudenstadt",
            48.463,
            8.414,
            "1",
        );

        let l_s = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("S3").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "S3".to_string(),
                long_name: "S3".to_string(),
                route_type: 109,
                service_class: "S".to_string(),
                is_long_distance: false,
            })
            .unwrap();
        let l_ice = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ICE").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ICE 591".to_string(),
                long_name: "ICE 591".to_string(),
                route_type: 101,
                service_class: "ICE".to_string(),
                is_long_distance: true,
            })
            .unwrap();
        let l_re14a = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("RE14a").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "RE 14a".to_string(),
                long_name: "RE 14a".to_string(),
                route_type: 106,
                service_class: "RE".to_string(),
                is_long_distance: false,
            })
            .unwrap();
        let l_re14b = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("RE14b").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "RE 14b".to_string(),
                long_name: "RE 14b".to_string(),
                route_type: 106,
                service_class: "RE".to_string(),
                is_long_distance: false,
            })
            .unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let st = |t: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(1_766_390_400 + t),
            dep: SchedEpoch::from_utc(1_766_390_400 + t),
            seq,
            pickup: true,
            drop_off: true,
        };
        // 0: SCH -> MAN (S-Bahn)
        b.add_trip(RawTrip {
            feed,
            line_key: l_s,
            id: TripId::new("sch_man").unwrap(),
            service_date: date,
            short_name: "S3".to_string(),
            headsign: "Mannheim".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![(s_sch, st(0, 1)), (s_man_curved, st(900, 2))],
        });
        // 1: MAN -> STR (ICE)
        b.add_trip(RawTrip {
            feed,
            line_key: l_ice,
            id: TripId::new("man_str").unwrap(),
            service_date: date,
            short_name: "591".to_string(),
            headsign: "Stuttgart".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![(s_man_4, st(1200, 1)), (s_str_15, st(3480, 2))],
        });
        // 2 & 3: BON -> STR coupled RE14a + RE14b (implicit wing coupling with NO block_id!)
        b.add_trip(RawTrip {
            feed,
            line_key: l_re14a,
            id: TripId::new("017699").unwrap(),
            service_date: date,
            short_name: "RE14a".to_string(),
            headsign: "Stuttgart".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (s_freu, st(0, 1)),
                (s_eut, st(1200, 2)),
                (s_bon, st(1800, 3)),
                (s_str_2, st(4200, 4)),
            ],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: l_re14b,
            id: TripId::new("017697").unwrap(),
            service_date: date,
            short_name: "RE14b".to_string(),
            headsign: "Stuttgart".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (s_horb, st(600, 1)),
                (s_eut, st(1200, 2)),
                (s_bon, st(1800, 3)),
                (s_str_2, st(4200, 4)),
            ],
        });
        // 4: STR -> MAN (ICE) + onward MAN -> SCH
        b.add_trip(RawTrip {
            feed,
            line_key: l_ice,
            id: TripId::new("str_man").unwrap(),
            service_date: date,
            short_name: "590".to_string(),
            headsign: "Frankfurt".to_string(),
            direction_id: Some(1),
            block_id: None,
            stop_times: vec![(s_str_15, st(0, 1)), (s_man_4, st(2280, 2))],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: l_s,
            id: TripId::new("man_sch").unwrap(),
            service_date: date,
            short_name: "S3".to_string(),
            headsign: "Schifferstadt".to_string(),
            direction_id: Some(1),
            block_id: None,
            stop_times: vec![(s_man_1, st(2700, 1)), (s_sch, st(3600, 2))],
        });

        let tt = b.build().unwrap();
        let rt = RtOverlay::empty();
        let view = TimetableRtView::new(&tt, &rt);
        let fp = NoopFormationProvider;

        // SCH -> MAN: curved approach at Mannheim must use central-portal exemption -> Middle!
        let leg_sch_man = mk_leg_from_tt(&tt, "sch_man", date, 0, 1, false);
        let leg_man_str = mk_leg_from_tt(&tt, "man_str", date, 0, 1, false);
        let adv_sch_man = compute_leg_boarding_advice(
            &view,
            &layouts,
            &fp,
            &leg_sch_man,
            Some(&leg_man_str),
            WalkPace::Normal,
        );
        let sg_sch_man = adv_sch_man
            .boarding_suggestion
            .expect("SCH->MAN should not abstain under central-portal exemption");
        assert_eq!(sg_sch_man.bucket, BoardingBucket::Middle);
        assert!(sg_sch_man.coach_range.is_none());

        // MAN -> STR: ICE at Stuttgart Kopfbahnhof -> Front, >= 300 m & >= 240 s!
        let adv_man_str =
            compute_leg_boarding_advice(&view, &layouts, &fp, &leg_man_str, None, WalkPace::Normal);
        let sg_man_str = adv_man_str.boarding_suggestion.unwrap();
        assert_eq!(sg_man_str.bucket, BoardingBucket::Front);
        assert!(
            sg_man_str.estimated_savings_m >= 300,
            "got {} m",
            sg_man_str.estimated_savings_m
        );
        assert!(
            sg_man_str.estimated_savings_sec >= 240,
            "got {} s",
            sg_man_str.estimated_savings_sec
        );

        // BON -> STR: implicit wing coupling RE14a+b (non-gangway BR 442) -> Front with ~108 m expected!
        let leg_bon_str = mk_leg_from_tt(&tt, "017699", date, 2, 3, false);
        let adv_bon_str =
            compute_leg_boarding_advice(&view, &layouts, &fp, &leg_bon_str, None, WalkPace::Normal);
        let sg_bon_str = adv_bon_str.boarding_suggestion.unwrap();
        assert_eq!(sg_bon_str.bucket, BoardingBucket::Front);
        assert!(
            sg_bon_str.portion_note.is_some(),
            "expected coupled-unit portion_note"
        );
        assert!(
            (68..=76).contains(&sg_bon_str.estimated_savings_m),
            "expected ~72 m within-unit savings for coupled non-gangway BR 442, got {}",
            sg_bon_str.estimated_savings_m
        );

        // STR -> MAN -> SCH: Middle at Mannheim!
        let leg_str_man = mk_leg_from_tt(&tt, "str_man", date, 0, 1, false);
        let leg_man_sch = mk_leg_from_tt(&tt, "man_sch", date, 0, 1, false);
        let adv_str_man = compute_leg_boarding_advice(
            &view,
            &layouts,
            &fp,
            &leg_str_man,
            Some(&leg_man_sch),
            WalkPace::Normal,
        );
        let sg_str_man = adv_str_man.boarding_suggestion.unwrap();
        assert_eq!(sg_str_man.bucket, BoardingBucket::Middle);
    }

    #[test]
    fn flugelzug_unknown_order_split_abstains_and_emits_portion_warning() {
        let layouts = load_repo_layouts();
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                rtr_core::OpenLicense::CcBySa4,
                None,
                "h".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mk_stop = |b: &mut TimetableBuilder, id: &str, name: &str, lat: f64, lon: f64| {
            b.add_stop(RawStop {
                feed,
                id: StopId::new(id).unwrap(),
                name: name.to_string(),
                lat,
                lon,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("1".to_string()),
                global_ref: Some(id.to_string()),
            })
            .unwrap()
        };
        let s_str = mk_stop(&mut b, "de:08111:6115:0:1", "Hauptbahnhof", 48.7834, 9.1802);
        let s_eut = mk_stop(&mut b, "de:08237:100:0:1", "Eutingen im Gäu", 48.478, 8.753);
        let s_freu = mk_stop(&mut b, "de:08237:300:0:1", "Freudenstadt", 48.463, 8.414);
        let s_horb = mk_stop(&mut b, "de:08237:200:0:1", "Horb", 48.442, 8.693);
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("RE14").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "RE 14".to_string(),
                long_name: "RE 14".to_string(),
                route_type: 106,
                service_class: "RE".to_string(),
                is_long_distance: false,
            })
            .unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let st = |t: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(1_766_390_400 + t),
            dep: SchedEpoch::from_utc(1_766_390_400 + t),
            seq,
            pickup: true,
            drop_off: true,
        };
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("re14a").unwrap(),
            service_date: date,
            short_name: "RE14a".to_string(),
            headsign: "Freudenstadt".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (s_str, st(0, 1)),
                (s_eut, st(2400, 2)),
                (s_freu, st(3600, 3)),
            ],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("re14b").unwrap(),
            service_date: date,
            short_name: "RE14b".to_string(),
            headsign: "Horb".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (s_str, st(0, 1)),
                (s_eut, st(2400, 2)),
                (s_horb, st(3000, 3)),
            ],
        });
        b.add_coupling(RawCoupling {
            kind: rtr_timetable::CouplingKind::Split,
            at_stop: s_eut,
            trip_a: TripId::new("re14a").unwrap(),
            trip_b: TripId::new("re14b").unwrap(),
            service_date: date,
        });
        let tt = b.build().unwrap();
        let rt = RtOverlay::empty();
        let view = TimetableRtView::new(&tt, &rt);
        let fp = NoopFormationProvider;

        let leg = mk_leg_from_tt(&tt, "re14a", date, 0, 2, false);
        let adv = compute_leg_boarding_advice(&view, &layouts, &fp, &leg, None, WalkPace::Normal);
        assert!(adv.boarding_suggestion.is_none());
        let warn = adv.portion_warning.expect("must emit portion_warning");
        assert!(warn.contains("Eutingen im Gäu"));
        assert!(warn.contains("Freudenstadt"));
    }

    #[test]
    fn abstains_on_expired_layout_canceled_stay_seated_and_small_savings() {
        let layouts = load_repo_layouts();
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                rtr_core::OpenLicense::CcBySa4,
                None,
                "h".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s_man = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08222:2417:0:4").unwrap(),
                name: "Mannheim Hbf".to_string(),
                lat: 49.4793,
                lon: 8.4689,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("4".to_string()),
                global_ref: Some("de:08222:2417:0:4".to_string()),
            })
            .unwrap();
        let s_str = b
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
        let s_bon = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08115:4510:0:2").unwrap(),
                name: "Bondorf (b Herrenberg)".to_string(),
                lat: 48.523,
                lon: 8.831,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("2".to_string()),
                global_ref: Some("de:08115:4510:0:2".to_string()),
            })
            .unwrap();
        let l_ice = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ICE").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ICE 591".to_string(),
                long_name: "ICE 591".to_string(),
                route_type: 101,
                service_class: "ICE".to_string(),
                is_long_distance: true,
            })
            .unwrap();
        let l_re = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("RE").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "RE 14".to_string(),
                long_name: "RE 14".to_string(),
                route_type: 106,
                service_class: "RE".to_string(),
                is_long_distance: false,
            })
            .unwrap();
        // Post-2027-12 cutover date for Stuttgart layout expiry test
        let d_2028 = NaiveDate::from_ymd_opt(2028, 2, 1).unwrap();
        let st_2028 = |t: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(1_832_976_000 + t),
            dep: SchedEpoch::from_utc(1_832_976_000 + t),
            seq,
            pickup: true,
            drop_off: true,
        };
        b.add_trip(RawTrip {
            feed,
            line_key: l_ice,
            id: TripId::new("ice_2028").unwrap(),
            service_date: d_2028,
            short_name: "591".to_string(),
            headsign: "Stuttgart".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![(s_man, st_2028(0, 1)), (s_str, st_2028(2400, 2))],
        });
        let d_2026 = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let st_2026 = |t: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(1_766_390_400 + t),
            dep: SchedEpoch::from_utc(1_766_390_400 + t),
            seq,
            pickup: true,
            drop_off: true,
        };
        // Short single RE arriving at Bondorf 210m through-track with central underpass -> < 50 m savings
        b.add_trip(RawTrip {
            feed,
            line_key: l_re,
            id: TripId::new("str_bon").unwrap(),
            service_date: d_2026,
            short_name: "RE 14".to_string(),
            headsign: "Freudenstadt".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![(s_str, st_2026(0, 1)), (s_bon, st_2026(2400, 2))],
        });
        let tt = b.build().unwrap();
        let rt = RtOverlay::empty();
        let view = TimetableRtView::new(&tt, &rt);
        let fp = NoopFormationProvider;

        // 1. Expired layout on 2028-02-01 (valid_until: "2027-12")
        let leg_2028 = mk_leg_from_tt(&tt, "ice_2028", d_2028, 0, 1, false);
        assert!(
            compute_leg_boarding_advice(&view, &layouts, &fp, &leg_2028, None, WalkPace::Normal)
                .boarding_suggestion
                .is_none()
        );

        // 2. Small savings (< 50 m) at Bondorf central underpass for 72.3 m single RE
        let leg_bon = mk_leg_from_tt(&tt, "str_bon", d_2026, 0, 1, false);
        assert!(
            compute_leg_boarding_advice(&view, &layouts, &fp, &leg_bon, None, WalkPace::Normal)
                .boarding_suggestion
                .is_none()
        );

        // 3. Canceled / stay-seated / non-rail abstentions
        let mut leg_canceled = leg_bon.clone();
        leg_canceled.rt_state = RealtimeState::Cancelled;
        assert!(
            compute_leg_boarding_advice(
                &view,
                &layouts,
                &fp,
                &leg_canceled,
                None,
                WalkPace::Normal
            )
            .boarding_suggestion
            .is_none()
        );

        let mut leg_ss_next = leg_bon.clone();
        leg_ss_next.is_stay_seated_from_prev = true;
        assert!(
            compute_leg_boarding_advice(
                &view,
                &layouts,
                &fp,
                &leg_bon,
                Some(&leg_ss_next),
                WalkPace::Normal
            )
            .boarding_suggestion
            .is_none()
        );

        let mut leg_bus = leg_bon;
        leg_bus.service_class = "BUS".to_string();
        assert!(
            compute_leg_boarding_advice(&view, &layouts, &fp, &leg_bus, None, WalkPace::Normal)
                .boarding_suggestion
                .is_none()
        );
    }

    #[test]
    fn tier_a_formation_provider_populates_coach_and_sector_range_while_tier_b_never_fabricates() {
        struct MockFormationProvider;
        impl FormationProvider for MockFormationProvider {
            fn formation_for_trip(
                &self,
                _journey_uid: Option<&JourneyUidV2>,
                _trip_idx: u32,
                _service_date: Option<ServiceDate>,
                _at_stop: &str,
            ) -> Option<LicensedFormation> {
                Some(LicensedFormation::Open(OpenPayload::new(
                    rtr_core::OpenLicense::CcBy4,
                    TrainFormation {
                        train_length_m: 346.0,
                        coaches: vec![
                            CoachSpan {
                                label: "29".to_string(),
                                sector: Some("A".to_string()),
                                s_start_m: 0.0,
                                s_end_m: 28.0,
                            },
                            CoachSpan {
                                label: "28".to_string(),
                                sector: Some("A".to_string()),
                                s_start_m: 28.0,
                                s_end_m: 56.0,
                            },
                        ],
                        sectors: vec![SectorSpan {
                            label: "A".to_string(),
                            s_start_m: 0.0,
                            s_end_m: 60.0,
                        }],
                        front_is_s0: Some(true),
                        source_feed: Some("opentransportdata.swiss".to_string()),
                    },
                )))
            }
        }

        let layouts = load_repo_layouts();
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                rtr_core::OpenLicense::CcBySa4,
                None,
                "h".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s_man = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08222:2417:0:4").unwrap(),
                name: "Mannheim Hbf".to_string(),
                lat: 49.4793,
                lon: 8.4689,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("4".to_string()),
                global_ref: Some("de:08222:2417:0:4".to_string()),
            })
            .unwrap();
        let s_str = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08111:6115:0:15").unwrap(),
                name: "Hauptbahnhof".to_string(),
                lat: 48.7834,
                lon: 9.1802,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("15".to_string()),
                global_ref: Some("de:08111:6115:0:15".to_string()),
            })
            .unwrap();
        let l_ice = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ICE").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ICE 591".to_string(),
                long_name: "ICE 591".to_string(),
                route_type: 101,
                service_class: "ICE".to_string(),
                is_long_distance: true,
            })
            .unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let st = |t: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(1_766_390_400 + t),
            dep: SchedEpoch::from_utc(1_766_390_400 + t),
            seq,
            pickup: true,
            drop_off: true,
        };
        b.add_trip(RawTrip {
            feed,
            line_key: l_ice,
            id: TripId::new("man_str").unwrap(),
            service_date: date,
            short_name: "591".to_string(),
            headsign: "Stuttgart".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![(s_man, st(0, 1)), (s_str, st(2400, 2))],
        });
        let tt = b.build().unwrap();
        let rt = RtOverlay::empty();
        let view = TimetableRtView::new(&tt, &rt);
        let leg = mk_leg_from_tt(&tt, "man_str", date, 0, 1, false);

        // Tier B (`NoopFormationProvider`): never fabricates coach_range or sector_range when empty
        let tier_b = compute_leg_boarding_advice(
            &view,
            &layouts,
            &NoopFormationProvider,
            &leg,
            None,
            WalkPace::Normal,
        )
        .boarding_suggestion
        .unwrap();
        assert_eq!(tier_b.tier, BoardingTier::TierB);
        assert!(tier_b.coach_range.is_none());
        assert!(tier_b.sector_range.is_none());

        // Tier A (`MockFormationProvider`): verified coach_range & sector_range populated
        let tier_a = compute_leg_boarding_advice(
            &view,
            &layouts,
            &MockFormationProvider,
            &leg,
            None,
            WalkPace::Normal,
        )
        .boarding_suggestion
        .unwrap();
        assert_eq!(tier_a.tier, BoardingTier::TierA);
        assert_eq!(tier_a.bucket, BoardingBucket::Front);
        assert_eq!(tier_a.coach_range.as_deref(), Some("29–28"));
        assert_eq!(tier_a.sector_range.as_deref(), Some("A"));
    }

    #[test]
    fn tier_a_front_is_s0_aligns_sign_and_uses_boarding_side_sectors() {
        // Boarding station has sectors A..E on Gl.1; alighting station is a through-track
        // approached in +s (axis 0 deg, north) with a single exit at s = 346m and sectors X..Z.
        // With front_is_s0 = Some(true), u=0 is at s=0 and u=1 (Back) is at s=346m.
        // Previously, positive approach t_sign=+1 collapsed s(u) = clamp(0 - 1*u*346) = 0!
        struct SplitFormationProvider;
        impl FormationProvider for SplitFormationProvider {
            fn formation_for_trip(
                &self,
                _journey_uid: Option<&JourneyUidV2>,
                _trip_idx: u32,
                _service_date: Option<ServiceDate>,
                at_stop: &str,
            ) -> Option<LicensedFormation> {
                if at_stop.contains("board") {
                    Some(LicensedFormation::Open(OpenPayload::new(
                        rtr_core::OpenLicense::CcBy4,
                        TrainFormation {
                            train_length_m: 346.0,
                            coaches: vec![
                                CoachSpan {
                                    label: "1".to_string(),
                                    sector: Some("E".to_string()),
                                    s_start_m: 300.0,
                                    s_end_m: 346.0,
                                },
                                CoachSpan {
                                    label: "12".to_string(),
                                    sector: Some("A".to_string()),
                                    s_start_m: 0.0,
                                    s_end_m: 40.0,
                                },
                            ],
                            sectors: vec![],
                            front_is_s0: Some(true),
                            source_feed: Some("opentransportdata.swiss".to_string()),
                        },
                    )))
                } else {
                    Some(LicensedFormation::Open(OpenPayload::new(
                        rtr_core::OpenLicense::CcBy4,
                        TrainFormation {
                            train_length_m: 346.0,
                            coaches: vec![],
                            sectors: vec![SectorSpan {
                                label: "WRONG_ALIGHT_SEC".to_string(),
                                s_start_m: 0.0,
                                s_end_m: 400.0,
                            }],
                            front_is_s0: Some(true),
                            source_feed: Some("opentransportdata.swiss".to_string()),
                        },
                    )))
                }
            }
        }

        let pl_cfg = PlatformLayoutsConfig {
            version: Some("1.0".into()),
            description: None,
            stations: vec![
                StationLayout {
                    eva: None,
                    ifopt_prefixes: vec!["de:09000:1".into()],
                    name: "BoardHub".into(),
                    hub_key: Some("boardhub".into()),
                    valid_from: None,
                    valid_until: None,
                    provenance: None,
                    license_tag: None,
                    tracks: vec![TrackLayout {
                        track: "1".into(),
                        ifopt_prefixes: vec![],
                        level: "surface".into(),
                        zone: "main".into(),
                        island_group: None,
                        length_m: 400.0,
                        is_stub_end: false,
                        buffer_stop_s_m: None,
                        axis_bearing_deg: Some(0.0),
                        portals: vec![ExitPortal {
                            s_m: 200.0,
                            kind: PortalKind::Underpass,
                            connects_zones: vec!["main".into()],
                            connects_tracks: vec![],
                            step_free: true,
                            weight: 1.0,
                        }],
                        ne5_boards: vec![],
                        sectors: vec![
                            SectorSpan {
                                label: "A".into(),
                                s_start_m: 0.0,
                                s_end_m: 80.0,
                            },
                            SectorSpan {
                                label: "E".into(),
                                s_start_m: 290.0,
                                s_end_m: 360.0,
                            },
                        ],
                        provenance: None,
                        license_tag: None,
                        valid_from: None,
                        valid_until: None,
                    }],
                },
                StationLayout {
                    eva: None,
                    ifopt_prefixes: vec!["de:09000:2".into()],
                    name: "AlightHub".into(),
                    hub_key: Some("alighthub".into()),
                    valid_from: None,
                    valid_until: None,
                    provenance: None,
                    license_tag: None,
                    tracks: vec![TrackLayout {
                        track: "2".into(),
                        ifopt_prefixes: vec![],
                        level: "surface".into(),
                        zone: "main".into(),
                        island_group: None,
                        length_m: 400.0,
                        is_stub_end: false,
                        buffer_stop_s_m: None,
                        axis_bearing_deg: Some(0.0),
                        portals: vec![ExitPortal {
                            s_m: 346.0,
                            kind: PortalKind::Overpass,
                            connects_zones: vec!["main".into()],
                            connects_tracks: vec![],
                            step_free: true,
                            weight: 1.0,
                        }],
                        ne5_boards: vec![],
                        sectors: vec![SectorSpan {
                            label: "Z_ALIGHT".to_string(),
                            s_start_m: 300.0,
                            s_end_m: 380.0,
                        }],
                        provenance: None,
                        license_tag: None,
                        valid_from: None,
                        valid_until: None,
                    }],
                },
            ],
        };
        let layouts = PlatformLayoutIndex::compile(pl_cfg);

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                rtr_core::OpenLicense::CcBySa4,
                None,
                "h".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s_board = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:09000:1:0:1:board").unwrap(),
                name: "BoardHub".to_string(),
                lat: 49.0,
                lon: 8.0,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("1".to_string()),
                global_ref: Some("de:09000:1".to_string()),
            })
            .unwrap();
        let s_alight = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:09000:2:0:2:alight").unwrap(),
                name: "AlightHub".to_string(),
                lat: 49.5,
                lon: 8.0,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("2".to_string()),
                global_ref: Some("de:09000:2".to_string()),
            })
            .unwrap();
        let l_ice = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ICE").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ICE 10".to_string(),
                long_name: "ICE 10".to_string(),
                route_type: 101,
                service_class: "ICE".to_string(),
                is_long_distance: true,
            })
            .unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let st = |t: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(1_766_390_400 + t),
            dep: SchedEpoch::from_utc(1_766_390_400 + t),
            seq,
            pickup: true,
            drop_off: true,
        };
        b.add_trip(RawTrip {
            feed,
            line_key: l_ice,
            id: TripId::new("t_s0").unwrap(),
            service_date: date,
            short_name: "10".to_string(),
            headsign: "AlightHub".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![(s_board, st(0, 1)), (s_alight, st(1800, 2))],
        });
        let tt = b.build().unwrap();
        let rt = RtOverlay::empty();
        let view = TimetableRtView::new(&tt, &rt);
        let leg = mk_leg_from_tt(&tt, "t_s0", date, 0, 1, false);

        let sug = compute_leg_boarding_advice(
            &view,
            &layouts,
            &SplitFormationProvider,
            &leg,
            None,
            WalkPace::Normal,
        )
        .boarding_suggestion
        .expect("Tier A with front_is_s0=Some(true) should recommend Back near s=346m");
        assert_eq!(sug.tier, BoardingTier::TierA);
        assert_eq!(sug.bucket, BoardingBucket::Back);
        assert_eq!(sug.sector_range.as_deref(), Some("E"));
        assert_eq!(sug.coach_range.as_deref(), Some("1"));
    }

    #[test]
    fn canceled_leg_suppresses_all_advice_direct_rationale_and_savings_sec_cap() {
        let layouts = load_repo_layouts();
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                rtr_core::OpenLicense::CcBySa4,
                None,
                "h".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mk_stop =
            |b: &mut TimetableBuilder, id: &str, name: &str, lat: f64, lon: f64, plat: &str| {
                b.add_stop(RawStop {
                    feed,
                    id: StopId::new(id).unwrap(),
                    name: name.to_string(),
                    lat,
                    lon,
                    kind: LocationKind::Platform,
                    parent_id: None,
                    tz: tz.clone(),
                    level: LevelTag::Surface,
                    platform_code: Some(plat.to_string()),
                    global_ref: Some(id.to_string()),
                })
                .unwrap()
            };
        let s_str = mk_stop(
            &mut b,
            "de:08111:6115:0:15",
            "Hauptbahnhof",
            48.7834,
            9.1802,
            "15",
        );
        let s_man_4 = mk_stop(
            &mut b,
            "de:08222:2417:0:4",
            "Mannheim Hbf",
            49.4793,
            8.4689,
            "4",
        );
        let s_man_1 = mk_stop(
            &mut b,
            "de:08222:2417:0:1",
            "Mannheim Hbf",
            49.4793,
            8.4689,
            "1",
        );
        let s_sch = mk_stop(
            &mut b,
            "de:07338:3430:0:1",
            "Schifferstadt",
            49.386,
            8.374,
            "1",
        );
        let l_ice = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ICE").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ICE 590".to_string(),
                long_name: "ICE 590".to_string(),
                route_type: 101,
                service_class: "ICE".to_string(),
                is_long_distance: true,
            })
            .unwrap();
        let l_s = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("S3").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "S3".to_string(),
                long_name: "S3".to_string(),
                route_type: 109,
                service_class: "S".to_string(),
                is_long_distance: false,
            })
            .unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let st = |t: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(1_766_390_400 + t),
            dep: SchedEpoch::from_utc(1_766_390_400 + t),
            seq,
            pickup: true,
            drop_off: true,
        };
        b.add_trip(RawTrip {
            feed,
            line_key: l_ice,
            id: TripId::new("str_man").unwrap(),
            service_date: date,
            short_name: "590".to_string(),
            headsign: "Frankfurt".to_string(),
            direction_id: Some(1),
            block_id: None,
            stop_times: vec![(s_str, st(0, 1)), (s_man_4, st(2280, 2))],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: l_s,
            id: TripId::new("man_sch").unwrap(),
            service_date: date,
            short_name: "S3".to_string(),
            headsign: "Schifferstadt".to_string(),
            direction_id: Some(1),
            block_id: None,
            stop_times: vec![(s_man_1, st(2700, 1)), (s_sch, st(3600, 2))],
        });
        let tt = b.build().unwrap();
        let rt = RtOverlay::empty();
        let view = TimetableRtView::new(&tt, &rt);
        let fp = NoopFormationProvider;
        let ctx = BoardingScoringContext {
            view: &view,
            platform_layouts: &layouts,
            formation_provider: &fp,
            hub_transfers: None,
        };

        let leg0 = mk_leg_from_tt(&tt, "str_man", date, 0, 1, false);
        let leg1 = mk_leg_from_tt(&tt, "man_sch", date, 0, 1, false);

        // Bug 3B: canceled leg0 suppresses onward leg1 advice, and canceled leg1 suppresses leg0.
        let mut leg0_canceled = leg0.clone();
        leg0_canceled.rt_state = RealtimeState::Cancelled;
        let advice_c0 =
            compute_itinerary_boarding_advice(&ctx, &[leg0_canceled, leg1.clone()], WalkPace::Fast);
        assert_eq!(advice_c0.len(), 2);
        assert!(advice_c0[0].boarding_suggestion.is_none());
        assert!(advice_c0[1].boarding_suggestion.is_none());

        let mut leg1_canceled = leg1.clone();
        leg1_canceled.rt_state = RealtimeState::Cancelled;
        let advice_c1 = compute_itinerary_boarding_advice(
            &ctx,
            &[leg0.clone(), leg1_canceled],
            WalkPace::Normal,
        );
        assert_eq!(advice_c1.len(), 2);
        assert!(advice_c1[0].boarding_suggestion.is_none());
        assert!(advice_c1[1].boarding_suggestion.is_none());
        assert!(
            compute_leg_boarding_advice(&view, &layouts, &fp, &leg0, Some(&leg1), WalkPace::Normal)
                .boarding_suggestion
                .is_some(),
            "baseline viable STR->MAN transfer should produce a suggestion"
        );
        let mut leg1_skipped = leg1.clone();
        leg1_skipped.rt_state = RealtimeState::Skipped;
        assert!(
            compute_leg_boarding_advice(
                &view,
                &layouts,
                &fp,
                &leg0,
                Some(&leg1_skipped),
                WalkPace::Normal,
            )
            .boarding_suggestion
            .is_none(),
            "skipped next leg should suppress transfer boarding suggestion"
        );

        // Bonus rationale: direct central-symmetric arrival omits "transfer"; transfer keeps it.
        let direct_adv =
            compute_leg_boarding_advice(&view, &layouts, &fp, &leg0, None, WalkPace::Normal);
        let direct_sug = direct_adv.boarding_suggestion.unwrap();
        assert!(
            !direct_sug.rationale.contains("transfer"),
            "direct rationale should omit 'transfer': {}",
            direct_sug.rationale
        );
        assert!(
            direct_sug
                .rationale
                .contains("is centrally positioned along the platform"),
            "unexpected direct rationale: {}",
            direct_sug.rationale
        );
        let tx_adv =
            compute_leg_boarding_advice(&view, &layouts, &fp, &leg0, Some(&leg1), WalkPace::Normal);
        let tx_sug = tx_adv.boarding_suggestion.unwrap();
        assert!(
            tx_sug.rationale.contains("transfer"),
            "transfer rationale should include 'transfer': {}",
            tx_sug.rationale
        );

        // Bug 3A guardrail: estimated_savings_sec is capped by base walk and paced walk.
        let mut tight_next = leg1;
        tight_next.base_transfer_walk_before_sec = 90;
        let uncapped_relaxed =
            compute_leg_boarding_advice(&view, &layouts, &fp, &leg0, None, WalkPace::Relaxed5)
                .boarding_suggestion
                .unwrap();
        assert!(
            uncapped_relaxed.estimated_savings_sec > 90,
            "expected uncapped Relaxed5 savings > 90s for Mannheim ICE, got {}s",
            uncapped_relaxed.estimated_savings_sec
        );
        let capped_relaxed = compute_leg_boarding_advice(
            &view,
            &layouts,
            &fp,
            &leg0,
            Some(&tight_next),
            WalkPace::Relaxed5,
        )
        .boarding_suggestion
        .unwrap();
        assert_eq!(capped_relaxed.estimated_savings_sec, 90);

        let capped_fast = compute_leg_boarding_advice(
            &view,
            &layouts,
            &fp,
            &leg0,
            Some(&tight_next),
            WalkPace::Fast,
        )
        .boarding_suggestion
        .unwrap();
        assert_eq!(capped_fast.estimated_savings_sec, 63);
    }
}
