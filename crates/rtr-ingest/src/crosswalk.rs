//! Shared station crosswalk, tiered stop resolver, platform normalization,
//! and UTC trip matcher used by GTFS-RT, DB OpenBoards, and SIRI-ET pollers.
//!
//! # Key invariants
//! - Station catalog joins use `stations.csv:db_id` **exclusively** (never `uic`,
//!   which collides with wrong stations such as Offenbach Ost for Berlin Hbf).
//! - Foreign stop references (`at:`, `ch:`, `pl:`, `it:`, `nl:`, `fr:`, `be:`,
//!   etc., and non-`80` 7-digit EVAs absent from the timetable) are skipped
//!   gracefully without dropping German calls of the same journey.
//! - `Timetable` matching uses UTC event epochs (`Aimed*Time` / `timeSchedule`)
//!   with a small window (`±1..2 min`) so overnight journeys match cleanly.
//! - Zero `unsafe`, zero panicking indexing, zero `unwrap`/`expect`/`panic`.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use chrono::NaiveDate;
use rtr_core::EpochSec;
use rtr_timetable::{ClusterIdx, StopIdx, Timetable, TripIdx, haversine_m};

use crate::error::IngestError;

/// Default maximum Haversine distance (meters) for `(lat, lon)` + name fallback.
pub const DEFAULT_MAX_GEO_MATCH_M: f64 = 500.0;
/// Tight distance threshold (meters) allowing token-overlap name match when
/// exact normalized names differ slightly.
const TIGHT_GEO_MATCH_M: f64 = 150.0;
/// Default UTC event tolerance (seconds) for trip matching (`±2 min`).
pub const DEFAULT_TRIP_MATCH_TOLERANCE_SEC: i64 = 120;

/// Cleans a raw platform label for display and `track_overrides`.
///
/// Suppresses empty strings and raw IFOPT identifiers (e.g.
/// `"de:07334:35001:4:2"`, `"ch:1:sloid:90:0:1"`) so `track_overrides`
/// never leaks internal stop IDs.
pub fn clean_platform_label(raw: Option<&str>) -> Option<String> {
    let s = raw?.trim();
    if s.is_empty() || is_raw_ifopt_like(s) {
        return None;
    }
    Some(s.to_string())
}

fn is_raw_ifopt_like(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.first().is_some_and(u8::is_ascii_alphabetic)
        && bytes.get(1).is_some_and(u8::is_ascii_alphabetic)
        && bytes.get(2) == Some(&b':')
        && s.matches(':').count() >= 2
}

fn strip_track_prefix(mut s: &str) -> &str {
    s = s.trim();
    for prefix in ["gleis ", "gl. ", "gl.", "gl "] {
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

/// Normalizes a platform label to its base track identifier:
/// - Strips optional trailing `_G` suffix first.
/// - Extracts the trailing quay/track segment on 5+-segment IFOPT IDs
///   (e.g. `"de:08111:6118:0:101"` -> `"101"`, `"de:07334:35001:4:2"` -> `"2"`),
///   and returns `""` for 3–4 segment station-level IFOPTs (e.g. `"de:08111:6115"`).
/// - Extracts the right-hand `<track>` token on `<island>:<track>`
///   (e.g. `"4:2"` -> `"2"`, `"1:15"` -> `"15"`, `"8:15a"` -> `"15"`).
/// - Strips `"Gleis "`/`"Gl. "`/`"Gl "` prefixes and trailing sector suffixes
///   (e.g. `"6D-F"` -> `"6"`, `" 7 A "` -> `"7"`, `"12B"` -> `"12"`,
///   `"Gleis 101a-c"` -> `"101"`).
///
/// Non-numeric platform names (e.g. `"Bus"`, `"S1"`) are returned trimmed and
/// uppercased.
pub fn normalize_platform_base(label: &str) -> String {
    let mut s = label.trim();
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

/// Normalizes a station name for fuzzy matching across OpenBoards, SIRI, and GTFS.
///
/// Folds German umlauts/eszett (`ä`->`ae`, `ö`->`oe`, `ü`->`ue`, `ß`->`ss`),
/// lowercases, replaces punctuation with spaces, expands `"hauptbahnhof"` to
/// `"hbf"`, and collapses repeated whitespace.
pub fn normalize_station_name(raw: &str) -> String {
    let mut folded = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            'ä' | 'Ä' => folded.push_str("ae"),
            'ö' | 'Ö' => folded.push_str("oe"),
            'ü' | 'Ü' => folded.push_str("ue"),
            'ß' => folded.push_str("ss"),
            'é' | 'è' | 'ê' | 'ë' | 'É' | 'È' | 'Ê' | 'Ë' => folded.push('e'),
            'á' | 'à' | 'â' | 'Á' | 'À' | 'Â' => folded.push('a'),
            'ó' | 'ò' | 'ô' | 'Ó' | 'Ò' | 'Ô' => folded.push('o'),
            'ú' | 'ù' | 'û' | 'Ú' | 'Ù' | 'Û' => folded.push('u'),
            c if c.is_ascii_alphanumeric() => folded.push(c.to_ascii_lowercase()),
            _ => folded.push(' '),
        }
    }
    let mut out = String::with_capacity(folded.len());
    for tok in folded.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        match tok {
            "hauptbahnhof" => out.push_str("hbf"),
            "bahnhof" => out.push_str("bf"),
            "fernbahnhof" => out.push_str("fernbf"),
            "regionalbahnhof" => out.push_str("regiobf"),
            "am" | "im" | "der" | "die" | "das" => {}
            other => out.push_str(other),
        }
    }
    // Strip any trailing space if stopwords were skipped at the end.
    out.trim().to_string()
}

/// Normalizes an IFOPT stop reference: trims, lowercases, and strips a trailing
/// `_G` suffix observed on `has-a.name` SIRI-ET German refs (e.g.
/// `"de:06412:10_G"` -> `"de:06412:10"`).
pub fn normalize_ifopt_ref(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut low = trimmed.to_ascii_lowercase();
    if let Some(stripped) = low.strip_suffix("_g") {
        low = stripped.to_string();
    }
    if low.len() >= 4
        && let Some(prefix) = low.get(..3)
    {
        let mut chars = prefix.chars();
        let (Some(c0), Some(c1), Some(c2)) = (chars.next(), chars.next(), chars.next()) else {
            return None;
        };
        if c0.is_ascii_alphabetic() && c1.is_ascii_alphabetic() && c2 == ':' {
            return Some(low);
        }
    }
    None
}

/// Extracts the station-level IFOPT prefix (e.g.
/// `"de:06412:10:15:3"` -> `"de:06412:10"`, `"de:06412:10_G"` -> `"de:06412:10"`).
///
/// For Swiss SLOID identifiers (`ch:1:sloid:<id>[:...]`), preserves the 4th
/// segment so distinct Swiss stations never collapse onto `"ch:1:sloid"`.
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

/// Normalizes an EVA / UIC numeric stop reference by stripping leading zeros
/// (e.g. `"000005400019"` -> `"5400019"`, `"000008000105"` -> `"8000105"`).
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
        return None;
    }
    Some(stripped.to_string())
}

/// Returns `true` if `raw` is clearly a non-German stop reference (e.g.
/// `at:...`, `ch:...`, `pl:...`, `it:...`, `nl:...`, `fr:...`, `be:...`, or a
/// 7-digit foreign EVA whose prefix is not `"80"`).
pub fn is_foreign_stop_ref(raw: &str) -> bool {
    if let Some(ifopt) = normalize_ifopt_ref(raw) {
        return !ifopt.starts_with("de:");
    }
    if let Some(eva) = normalize_eva_ref(raw) {
        return eva.len() == 7 && !eva.starts_with("80");
    }
    false
}

/// Normalizes a train category token (e.g. `"ice"` -> `"ICE"`, `"NRE"` -> `"RE"`).
pub fn normalize_train_category(raw: &str) -> String {
    let up = raw.trim().to_ascii_uppercase();
    match up.as_str() {
        "NRE" | "DRE" => "RE".to_string(),
        "NRB" | "DRB" => "RB".to_string(),
        "S-BAHN" | "SBAHN" | "DRS" | "DBS" | "MDS" => "S".to_string(),
        _ => up,
    }
}

/// Returns the canonical compatibility family for a normalized train category.
///
/// - High-speed LD: `ICE`, `ECE`, `TGV`, `EST`, `ES`, `RJ`, `RJX` -> `"HS"`
/// - Intercity LD: `IC`, `EC`, `EN`, `NJ`, `FLX`, `THA`, `WB` -> `"IC"`
/// - Regional cross-match: `RE`, `RB`, `IRE`, `REX`, `MEX`, `RRX` -> `"REG"`
/// - Urban rail: `S` -> `"S"`
pub fn train_category_family(raw: &str) -> &'static str {
    let cat = normalize_train_category(raw);
    match cat.as_str() {
        "ICE" | "ECE" | "TGV" | "EST" | "ES" | "RJ" | "RJX" => "HS",
        "IC" | "EC" | "EN" | "NJ" | "FLX" | "THA" | "EUR" | "WB" => "IC",
        "RE" | "RB" | "REG" | "IRE" | "REX" | "MEX" | "RRX" | "VIA" | "HLB" | "ERX" | "ERB"
        | "ME" | "MRB" | "ALX" | "ARV" | "ABR" | "BRB" | "NEB" | "ODE" | "ODEG" | "OE" | "SWE"
        | "BOB" | "WFB" | "NWB" | "ENB" | "NX" | "NXR" | "TR" | "TRI" | "AG" | "VBG" | "CAN"
        | "GAB" => "REG",
        "S" => "S",
        _ => "OTHER",
    }
}

/// Infers a known normalized train category from a line label prefix
/// (e.g. `"RE 1 (RRX)"` -> `Some("RE")`, `"RB48"` -> `Some("RB")`,
/// `"MEX 14"` -> `Some("MEX")`, `"123"` -> `None`).
pub fn infer_category_from_line_name(raw_line: &str) -> Option<String> {
    let alpha: String = raw_line
        .trim()
        .chars()
        .take_while(|c| c.is_ascii_alphabetic())
        .collect();
    if alpha.is_empty() {
        return None;
    }
    let cat = normalize_train_category(&alpha);
    (train_category_family(&cat) != "OTHER").then_some(cat)
}

/// Extracts the normalized numeric train number (stripping leading zeros).
pub fn normalize_train_number(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Prefer the last all-digit whitespace/punctuation-delimited token (e.g. "ICE 02804" -> "2804").
    let mut best: Option<&str> = None;
    let mut cur_start: Option<usize> = None;
    for (idx, b) in trimmed.bytes().enumerate() {
        if b.is_ascii_digit() {
            if cur_start.is_none() {
                cur_start = Some(idx);
            }
        } else if let Some(start) = cur_start.take()
            && let Some(slice) = trimmed.get(start..idx)
        {
            best = Some(slice);
        }
    }
    if let Some(start) = cur_start
        && let Some(slice) = trimmed.get(start..)
    {
        best = Some(slice);
    }
    let digits = best?;
    let stripped = digits.trim_start_matches('0');
    if stripped.is_empty() {
        Some("0".to_string())
    } else {
        Some(stripped.to_string())
    }
}

/// Normalizes a line token by stripping parenthetical brand suffixes (e.g.
/// `"RE 1 (RRX)"` -> `"RE1"`), spaces/punctuation, and uppercasing
/// (e.g. `"RE 55"` -> `"RE55"`, `"ice 12"` -> `"ICE12"`).
pub fn normalize_line_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut paren_depth = 0u32;
    for c in raw.chars() {
        match c {
            '(' => paren_depth = paren_depth.saturating_add(1),
            ')' => paren_depth = paren_depth.saturating_sub(1),
            _ if paren_depth == 0 && c.is_ascii_alphanumeric() => {
                out.push(c.to_ascii_uppercase());
            }
            _ => {}
        }
    }
    if out.is_empty() {
        raw.chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_uppercase())
            .collect()
    } else {
        out
    }
}

/// Entry from `data/openboards_hubs.json` (joined strictly on `stations.csv:db_id`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(
    any(feature = "http", feature = "openboards", feature = "eu-xml"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct HubEntry {
    pub eva: String,
    pub name: String,
    pub lat: f64,
    pub lon: f64,
    pub tier: u8,
    #[cfg_attr(
        any(feature = "http", feature = "openboards", feature = "eu-xml"),
        serde(default)
    )]
    pub hub_key: Option<String>,
    #[cfg_attr(
        any(feature = "http", feature = "openboards", feature = "eu-xml"),
        serde(default)
    )]
    pub ifopt_prefix: Option<String>,
}

/// Station coordinate/name reference loaded from optional `stations.csv` (`db_id` only).
#[derive(Debug, Clone, PartialEq)]
pub struct StationRef {
    pub eva: String,
    pub name: String,
    pub lat: f64,
    pub lon: f64,
    pub ifopt_prefix: Option<String>,
}

#[cfg(any(feature = "http", feature = "openboards", feature = "eu-xml"))]
#[derive(serde::Deserialize)]
struct HubCatalogFile {
    hubs: Vec<HubEntry>,
}

/// Bidirectional EVA <-> IFOPT <-> `(lat, lon, name)` catalog shared by
/// OpenBoards and SIRI-ET pollers.
#[derive(Debug, Clone, Default)]
pub struct StationCrosswalk {
    hubs_by_eva: BTreeMap<String, HubEntry>,
    extra_by_eva: HashMap<String, StationRef>,
    eva_by_ifopt_prefix: HashMap<String, String>,
}

impl StationCrosswalk {
    pub fn empty() -> Self {
        Self::default()
    }

    /// Parses a hub catalog JSON string (`data/openboards_hubs.json` format).
    #[cfg(any(feature = "http", feature = "openboards", feature = "eu-xml"))]
    pub fn from_hubs_json_str(json: &str) -> Result<Self, IngestError> {
        let parsed: HubCatalogFile = serde_json::from_str(json)
            .map_err(|e| IngestError::InvalidCrosswalk(format!("invalid hub catalog JSON: {e}")))?;
        let mut cw = Self::default();
        for mut hub in parsed.hubs {
            if let Some(eva) = normalize_eva_ref(&hub.eva) {
                hub.eva = eva;
            } else {
                continue;
            }
            if !hub.lat.is_finite() || !hub.lon.is_finite() {
                continue;
            }
            hub.ifopt_prefix = hub.ifopt_prefix.as_deref().and_then(ifopt_station_prefix);
            if let Some(ref pref) = hub.ifopt_prefix {
                cw.eva_by_ifopt_prefix.insert(pref.clone(), hub.eva.clone());
            }
            cw.hubs_by_eva.insert(hub.eva.clone(), hub);
        }
        Ok(cw)
    }

    /// Loads `data/openboards_hubs.json` from disk.
    #[cfg(any(feature = "http", feature = "openboards", feature = "eu-xml"))]
    pub fn load_hubs_json_file(path: &Path) -> Result<Self, IngestError> {
        let text = fs::read_to_string(path)?;
        Self::from_hubs_json_str(&text)
    }

    /// Loads additional station rows from a `stations.csv` file, joining
    /// strictly on the `db_id` column (**never** `uic`).
    ///
    /// Rejects Mobilithek parquet paths defensively.
    pub fn load_stations_csv_db_id(&mut self, path: &Path) -> Result<usize, IngestError> {
        let path_str = path.to_string_lossy();
        if path_str.contains("mobilithek") && path_str.ends_with(".parquet") {
            return Err(IngestError::InvalidCrosswalk(
                "refusing to load mobilithek parquet into station crosswalk".to_string(),
            ));
        }
        let text = fs::read_to_string(path)?;
        self.parse_stations_csv_db_id(&text)
    }

    /// Parses `stations.csv` text using strictly the `db_id` column (never `uic`).
    pub fn parse_stations_csv_db_id(&mut self, csv_text: &str) -> Result<usize, IngestError> {
        let mut lines = csv_text.lines();
        let Some(header_line) = lines.next() else {
            return Ok(0);
        };
        let sep = if header_line.contains(';') && !header_line.contains(',') {
            ';'
        } else {
            ','
        };
        let headers = split_csv_line(header_line.trim_start_matches('\u{feff}'), sep);
        let col = |names: &[&str]| -> Option<usize> {
            headers.iter().position(|h| {
                let norm = h.trim().to_ascii_lowercase();
                names.iter().any(|&n| norm == n)
            })
        };
        let Some(db_id_idx) = col(&["db_id"]) else {
            return Err(IngestError::InvalidCrosswalk(
                "stations.csv missing required `db_id` column (never fall back to `uic`)"
                    .to_string(),
            ));
        };
        let name_idx = col(&["name", "stop_name"]);
        let lat_idx = col(&["latitude", "lat", "stop_lat"]);
        let lon_idx = col(&["longitude", "lon", "lng", "stop_lon"]);
        let ifopt_idx = col(&["ifopt", "ifopt_prefix", "dhid"]);

        let mut added = 0usize;
        for line in lines {
            if line.trim().is_empty() {
                continue;
            }
            let fields = split_csv_line(line, sep);
            let Some(raw_eva) = fields.get(db_id_idx) else {
                continue;
            };
            let Some(eva) = normalize_eva_ref(raw_eva) else {
                continue;
            };
            let name = name_idx
                .and_then(|i| fields.get(i))
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            let (Some(lat), Some(lon)) = (
                lat_idx
                    .and_then(|i| fields.get(i))
                    .and_then(|s| s.trim().parse::<f64>().ok()),
                lon_idx
                    .and_then(|i| fields.get(i))
                    .and_then(|s| s.trim().parse::<f64>().ok()),
            ) else {
                continue;
            };
            if !lat.is_finite()
                || !lon.is_finite()
                || !(-90.0..=90.0).contains(&lat)
                || !(-180.0..=180.0).contains(&lon)
            {
                continue;
            }
            let ifopt_prefix = ifopt_idx
                .and_then(|i| fields.get(i))
                .and_then(|s| ifopt_station_prefix(s));
            if let Some(ref pref) = ifopt_prefix {
                self.eva_by_ifopt_prefix
                    .entry(pref.clone())
                    .or_insert_with(|| eva.clone());
            }
            self.extra_by_eva.insert(
                eva.clone(),
                StationRef {
                    eva,
                    name,
                    lat,
                    lon,
                    ifopt_prefix,
                },
            );
            added = added.saturating_add(1);
        }
        Ok(added)
    }

    pub fn hub(&self, eva: &str) -> Option<&HubEntry> {
        let norm = normalize_eva_ref(eva)?;
        self.hubs_by_eva.get(&norm)
    }

    pub fn hubs(&self) -> impl Iterator<Item = &HubEntry> {
        self.hubs_by_eva.values()
    }

    /// Returns hubs for `tier` sorted deterministically by EVA.
    pub fn tier_hubs(&self, tier: u8) -> Vec<&HubEntry> {
        self.hubs_by_eva
            .values()
            .filter(|h| h.tier == tier)
            .collect()
    }

    pub fn hub_count(&self) -> usize {
        self.hubs_by_eva.len()
    }

    /// Dynamically learns a station-level 3-segment IFOPT prefix for an EVA
    /// that lacks one (e.g. Tier-1 hubs `8003368` Köln Messe/Deutz and
    /// `8000263` Münster (Westf) Hbf). Returns `true` if newly learned.
    pub fn learn_ifopt_prefix(&mut self, eva: &str, raw_ifopt: &str) -> bool {
        let (Some(norm_eva), Some(pref)) =
            (normalize_eva_ref(eva), ifopt_station_prefix(raw_ifopt))
        else {
            return false;
        };
        if !pref.starts_with("de:") {
            return false;
        }
        let mut learned = false;
        if let Some(hub) = self.hubs_by_eva.get_mut(&norm_eva)
            && hub.ifopt_prefix.is_none()
        {
            hub.ifopt_prefix = Some(pref.clone());
            learned = true;
        }
        if let Some(extra) = self.extra_by_eva.get_mut(&norm_eva)
            && extra.ifopt_prefix.is_none()
        {
            extra.ifopt_prefix = Some(pref.clone());
            learned = true;
        }
        if let std::collections::hash_map::Entry::Vacant(e) = self.eva_by_ifopt_prefix.entry(pref) {
            e.insert(norm_eva);
            learned = true;
        }
        learned
    }

    pub fn eva_for_ifopt(&self, raw_ifopt: &str) -> Option<&str> {
        let pref = ifopt_station_prefix(raw_ifopt)?;
        self.eva_by_ifopt_prefix.get(&pref).map(String::as_str)
    }

    pub fn station_ifopt_prefix(&self, eva: &str) -> Option<&str> {
        let norm = normalize_eva_ref(eva)?;
        if let Some(hub) = self.hubs_by_eva.get(&norm)
            && let Some(ref p) = hub.ifopt_prefix
        {
            return Some(p.as_str());
        }
        self.extra_by_eva
            .get(&norm)
            .and_then(|s| s.ifopt_prefix.as_deref())
    }

    pub fn station_coords(&self, eva: &str) -> Option<(f64, f64, &str)> {
        let norm = normalize_eva_ref(eva)?;
        if let Some(hub) = self.hubs_by_eva.get(&norm) {
            return Some((hub.lat, hub.lon, hub.name.as_str()));
        }
        self.extra_by_eva
            .get(&norm)
            .map(|s| (s.lat, s.lon, s.name.as_str()))
    }

    /// Iterates every known station `(eva, lat, lon, name, ifopt_prefix)` across
    /// both curated hub entries and `stations.csv` (`db_id`) rows in deterministic order.
    pub fn iter_all_stations(&self) -> Vec<(&str, f64, f64, &str, Option<&str>)> {
        let mut by_eva: BTreeMap<&str, (f64, f64, &str, Option<&str>)> = BTreeMap::new();
        for (eva, s) in &self.extra_by_eva {
            by_eva.insert(
                eva.as_str(),
                (s.lat, s.lon, s.name.as_str(), s.ifopt_prefix.as_deref()),
            );
        }
        for (eva, h) in &self.hubs_by_eva {
            by_eva.insert(
                eva.as_str(),
                (h.lat, h.lon, h.name.as_str(), h.ifopt_prefix.as_deref()),
            );
        }
        by_eva
            .into_iter()
            .map(|(eva, (lat, lon, name, ifopt))| (eva, lat, lon, name, ifopt))
            .collect()
    }
}

/// Minimal RFC-4180 single-line CSV splitter (supports double-quoted fields and
/// escaped `""` quotes without panicking or indexing).
fn split_csv_line(line: &str, sep: char) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '"' && cur.is_empty() {
            in_quotes = true;
        } else if ch == sep {
            fields.push(std::mem::take(&mut cur));
        } else {
            cur.push(ch);
        }
    }
    fields.push(cur);
    fields
}

/// Which tier produced a [`StopResolveOutcome::Resolved`] match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopResolveTier {
    /// Exact normalized IFOPT match against `Stop::id` or `Stop::global_ref`.
    ExactIfopt,
    /// Exact normalized EVA/UIC match against `Stop::id` or `Stop::global_ref`.
    ExactEva,
    /// 3-segment station-level IFOPT prefix match against timetable clusters.
    PrefixIfopt,
    /// `(lat, lon)` + normalized station name match within `<= 500 m`.
    GeoName,
}

/// Outcome of resolving an external stop reference against a [`Timetable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopResolveOutcome {
    Resolved {
        cluster: ClusterIdx,
        stop: Option<StopIdx>,
        tier: StopResolveTier,
    },
    /// Clearly foreign stop ref (e.g. `at:`, `ch:`, `pl:`, or non-`80` EVA) not
    /// present in this timetable. Callers should skip gracefully without
    /// dropping German calls of the same journey.
    ForeignSkipped,
    Unmatched,
}

struct ClusterGeoEntry {
    cluster: ClusterIdx,
    lat: f64,
    lon: f64,
    norm_name: String,
}

/// Tiered stop resolver mapping external IFOPT/EVA/geo references to
/// [`Timetable`] clusters and optional exact platform [`StopIdx`].
pub struct TieredStopResolver {
    by_ifopt: HashMap<String, (StopIdx, ClusterIdx)>,
    by_eva: HashMap<String, (StopIdx, ClusterIdx)>,
    by_ifopt_prefix: HashMap<String, ClusterIdx>,
    /// Coarse ~1 km grid cell `(lat_bucket, lon_bucket)` -> indices into `clusters`.
    geo_grid: HashMap<(i32, i32), Vec<usize>>,
    clusters: Vec<ClusterGeoEntry>,
    max_geo_match_m: f64,
}

impl TieredStopResolver {
    pub fn build(tt: &Timetable, _crosswalk: &StationCrosswalk) -> Self {
        Self::build_with_radius(tt, DEFAULT_MAX_GEO_MATCH_M)
    }

    pub fn build_with_radius(tt: &Timetable, max_geo_match_m: f64) -> Self {
        let mut by_ifopt = HashMap::new();
        let mut by_eva = HashMap::new();
        let mut by_ifopt_prefix: HashMap<String, ClusterIdx> = HashMap::new();

        for (i, stop) in tt.stops().iter().enumerate() {
            let Ok(idx_u32) = u32::try_from(i) else {
                break;
            };
            let sidx = StopIdx(idx_u32);
            let cluster = stop.cluster;
            for raw_ref in [Some(stop.id.as_str()), stop.global_ref.as_deref()]
                .into_iter()
                .flatten()
            {
                if let Some(ifopt) = normalize_ifopt_ref(raw_ref) {
                    by_ifopt.entry(ifopt.clone()).or_insert((sidx, cluster));
                    if let Some(pref) = ifopt_station_prefix(&ifopt) {
                        by_ifopt_prefix.entry(pref).or_insert(cluster);
                    }
                } else if let Some(eva) = normalize_eva_ref(raw_ref) {
                    by_eva.entry(eva).or_insert((sidx, cluster));
                }
            }
        }

        let mut clusters = Vec::with_capacity(tt.clusters().len());
        let mut geo_grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        for (i, cl) in tt.clusters().iter().enumerate() {
            let Ok(idx_u32) = u32::try_from(i) else {
                break;
            };
            if !cl.lat.is_finite() || !cl.lon.is_finite() {
                continue;
            }
            let pos = clusters.len();
            let cell = geo_cell(cl.lat, cl.lon);
            geo_grid.entry(cell).or_default().push(pos);
            clusters.push(ClusterGeoEntry {
                cluster: ClusterIdx(idx_u32),
                lat: cl.lat,
                lon: cl.lon,
                norm_name: normalize_station_name(&cl.name),
            });
        }

        Self {
            by_ifopt,
            by_eva,
            by_ifopt_prefix,
            geo_grid,
            clusters,
            max_geo_match_m: max_geo_match_m.max(1.0),
        }
    }

    /// Resolves an external stop reference through Tier (a) exact IFOPT/EVA
    /// (covering DELFI) and Tier (b) `(lat, lon)` + normalized name `<= 500 m`
    /// (covering `fv_free` / `rv_free` opaque stop IDs).
    pub fn resolve(
        &self,
        eva: Option<&str>,
        ifopt: Option<&str>,
        name_hint: Option<&str>,
        lat_lon: Option<(f64, f64)>,
        crosswalk: &StationCrosswalk,
    ) -> StopResolveOutcome {
        // Tier (a1): exact normalized IFOPT (strips trailing `_G`).
        if let Some(raw_ifopt) = ifopt
            && let Some(norm) = normalize_ifopt_ref(raw_ifopt)
            && let Some(&(stop, cluster)) = self.by_ifopt.get(&norm)
        {
            return StopResolveOutcome::Resolved {
                cluster,
                stop: Some(stop),
                tier: StopResolveTier::ExactIfopt,
            };
        }

        // Tier (a2): exact normalized EVA (strips leading zeros from 12-digit refs).
        let norm_eva = eva.and_then(normalize_eva_ref);
        if let Some(ref e) = norm_eva
            && let Some(&(stop, cluster)) = self.by_eva.get(e)
        {
            return StopResolveOutcome::Resolved {
                cluster,
                stop: Some(stop),
                tier: StopResolveTier::ExactEva,
            };
        }

        // Tier (a3): 3-segment station-level IFOPT prefix (direct or via crosswalk).
        let prefix_candidate = ifopt.and_then(ifopt_station_prefix).or_else(|| {
            norm_eva
                .as_deref()
                .and_then(|e| crosswalk.station_ifopt_prefix(e))
                .map(str::to_string)
        });
        if let Some(ref pref) = prefix_candidate
            && let Some(&cluster) = self.by_ifopt_prefix.get(pref)
        {
            return StopResolveOutcome::Resolved {
                cluster,
                stop: None,
                tier: StopResolveTier::PrefixIfopt,
            };
        }

        // Skip clearly foreign refs once exact/prefix timetable lookups miss,
        // unless the crosswalk maps this border-station IFOPT to a German EVA
        // (e.g. Basel Bad Bf `ch:1:sloid:90` -> `8000026`).
        let crosswalk_de_eva = ifopt
            .and_then(|i| crosswalk.eva_for_ifopt(i))
            .is_some_and(|e| !is_foreign_stop_ref(e));
        let ifopt_is_foreign = ifopt.is_some_and(is_foreign_stop_ref);
        let eva_is_foreign = eva.is_some_and(is_foreign_stop_ref);
        if ((ifopt_is_foreign && !crosswalk_de_eva) && (eva.is_none() || eva_is_foreign))
            || (eva_is_foreign && ifopt.is_none())
        {
            return StopResolveOutcome::ForeignSkipped;
        }

        // Tier (b): fallback via (lat, lon) + normalized station name <= 500 m.
        // Also resolve station coordinates/name via crosswalk.eva_for_ifopt when
        // only an IFOPT is supplied (critical for SIRI-ET on opaque-ID gtfs.de feeds).
        let eff_eva = norm_eva
            .as_deref()
            .or_else(|| ifopt.and_then(|i| crosswalk.eva_for_ifopt(i)));
        let cw_info = eff_eva.and_then(|e| crosswalk.station_coords(e));
        let coords = lat_lon.or_else(|| cw_info.map(|(lat, lon, _)| (lat, lon)));
        let eff_name = name_hint
            .filter(|s| !s.trim().is_empty())
            .or_else(|| cw_info.map(|(_, _, n)| n));

        if let Some((lat, lon)) = coords
            && lat.is_finite()
            && lon.is_finite()
            && let Some(cluster) = self.resolve_geo_name(lat, lon, eff_name)
        {
            return StopResolveOutcome::Resolved {
                cluster,
                stop: None,
                tier: StopResolveTier::GeoName,
            };
        }

        StopResolveOutcome::Unmatched
    }

    fn resolve_geo_name(&self, lat: f64, lon: f64, name_hint: Option<&str>) -> Option<ClusterIdx> {
        let norm_hint = name_hint.map(normalize_station_name).unwrap_or_default();
        let (clat, clon) = geo_cell(lat, lon);
        // Grid cells are ~0.01 deg (~1.1 km lat, ~0.7 km lon in DE), so ±1 covers > 500 m.
        let mut best: Option<(u8, f64, ClusterIdx)> = None;
        for dlat in -1..=1 {
            for dlon in -1..=1 {
                let Some(indices) = self.geo_grid.get(&(clat + dlat, clon + dlon)) else {
                    continue;
                };
                for &idx in indices {
                    let Some(entry) = self.clusters.get(idx) else {
                        continue;
                    };
                    let dist = haversine_m(lat, lon, entry.lat, entry.lon);
                    if dist > self.max_geo_match_m {
                        continue;
                    }
                    let score = if !norm_hint.is_empty() && entry.norm_name == norm_hint {
                        0u8
                    } else if !norm_hint.is_empty()
                        && (entry.norm_name.contains(&norm_hint)
                            || norm_hint.contains(&entry.norm_name))
                    {
                        1u8
                    } else if !norm_hint.is_empty()
                        && shares_significant_token(&norm_hint, &entry.norm_name)
                    {
                        2u8
                    } else if dist <= TIGHT_GEO_MATCH_M && norm_hint.is_empty() {
                        3u8
                    } else {
                        continue;
                    };
                    let cand = (score, dist, entry.cluster);
                    let replace = match best {
                        None => true,
                        Some((bs, bd, _)) => score < bs || (score == bs && dist < bd),
                    };
                    if replace {
                        best = Some(cand);
                    }
                }
            }
        }
        best.map(|(_, _, cl)| cl)
    }
}

fn geo_cell(lat: f64, lon: f64) -> (i32, i32) {
    // ~0.01 deg grid (~1.1 km lat).
    ((lat * 100.0).floor() as i32, (lon * 100.0).floor() as i32)
}

fn shares_significant_token(a: &str, b: &str) -> bool {
    a.split_whitespace().any(|ta| {
        ta.len() >= 3
            && !matches!(ta, "hbf" | "bf" | "nord" | "sued" | "ost" | "west")
            && b.split_whitespace().any(|tb| tb == ta)
    })
}

/// Which scheduled event timestamp to match at a cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TripEventKind {
    Departure,
    Arrival,
}

/// Lookup key for matching an external OpenBoards or SIRI-ET event to a static
/// [`TripIdx`] and stop position.
#[derive(Debug, Clone)]
pub struct TripMatchKey<'a> {
    pub service_date: Option<NaiveDate>,
    pub category: &'a str,
    pub train_number: Option<&'a str>,
    pub line_name: Option<&'a str>,
    pub cluster: ClusterIdx,
    /// Scheduled event UTC epoch seconds (`Aimed*Time` / `timeSchedule`).
    pub sched_epoch_sec: i64,
    pub event_kind: TripEventKind,
    /// Maximum allowed difference between static and external UTC event epoch.
    pub tolerance_sec: i64,
}

/// Resolved static trip and stop position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TripMatch {
    pub trip_idx: TripIdx,
    pub stop_pos: usize,
}

type BestMatchSet = ((u8, i64), Vec<(TripMatch, i64)>);

/// Compact `(ClusterIdx, epoch_min)` index over a [`Timetable`] for fast UTC
/// trip matching across overnight journeys, `RE`/`RB` cross-matches, and LD
/// brand aliases.
pub struct TripMatcher {
    by_cluster_dep_min: HashMap<(ClusterIdx, i64), Vec<(TripIdx, u32)>>,
    by_cluster_arr_min: HashMap<(ClusterIdx, i64), Vec<(TripIdx, u32)>>,
}

impl TripMatcher {
    pub fn build(tt: &Timetable) -> Self {
        let mut by_cluster_dep_min: HashMap<(ClusterIdx, i64), Vec<(TripIdx, u32)>> =
            HashMap::new();
        let mut by_cluster_arr_min: HashMap<(ClusterIdx, i64), Vec<(TripIdx, u32)>> =
            HashMap::new();

        for i in 0..tt.n_trips() {
            let Ok(ti) = u32::try_from(i) else {
                break;
            };
            let tidx = TripIdx(ti);
            let stops = tt.stops_of_trip(tidx);
            let times = tt.stop_times_of_trip(tidx);
            for (pos, (&sidx, st)) in stops.iter().zip(times.iter()).enumerate() {
                let Ok(pos_u32) = u32::try_from(pos) else {
                    break;
                };
                let Some(cluster) = tt.cluster_of(sidx) else {
                    continue;
                };
                let dep_min = st.dep.get().div_euclid(60);
                by_cluster_dep_min
                    .entry((cluster, dep_min))
                    .or_default()
                    .push((tidx, pos_u32));
                let arr_min = st.arr.get().div_euclid(60);
                by_cluster_arr_min
                    .entry((cluster, arr_min))
                    .or_default()
                    .push((tidx, pos_u32));
            }
        }

        Self {
            by_cluster_dep_min,
            by_cluster_arr_min,
        }
    }

    /// Matches a live event against the timetable using `(cluster, UTC epoch ± tol)`
    /// plus normalized `(category, train_number)` / `line_name`.
    ///
    /// Returns `None` when no trip matches or when two distinct trips tie with
    /// the exact same best tier and timestamp distance (never guesses blindly).
    pub fn match_trip(&self, tt: &Timetable, key: &TripMatchKey<'_>) -> Option<TripMatch> {
        let tol = key.tolerance_sec.max(0);
        let center_min = key.sched_epoch_sec.div_euclid(60);
        let min_span = (tol.saturating_add(59) / 60).saturating_add(1);
        let (_, best_matches) = self.collect_best_matches(tt, key, tol, center_min, min_span)?;
        if best_matches.len() == 1 {
            best_matches.into_iter().next().map(|(m, _)| m)
        } else {
            None
        }
    }

    /// Resolves tied [`match_trip`](Self::match_trip) candidates caused by
    /// duplicate feeds or codeshare agencies representing the same physical
    /// departure (e.g. `fv_free` `IC 87` vs `rv_free` codeshare `IC87`, or
    /// `ODEG HAFAS` vs `Ostdeutsche Eisenbahn GmbH` `RE1`).
    ///
    /// Called only when `match_trip` returns `None`:
    /// 1. Filters tied best-rank matches by `origin_cluster` (in `stops[..=pos]`)
    ///    and `dest_cluster` (in `stops[pos..]`) when known. If a single
    ///    candidate survives, returns it.
    /// 2. Otherwise returns all surviving tied candidates **only** when every
    ///    survivor matches on an explicit line or train number (`tier <= 5`),
    ///    shares the exact same scheduled epoch (`sched_sec`), has distinct
    ///    `(line.feed, line.agency)`, and either passes at least one known
    ///    direction endpoint (requiring adjacent stop equality when the
    ///    downstream/upstream endpoint is missing) or shares the adjacent stop
    ///    cluster in travel direction.
    pub fn match_trip_duplicates(
        &self,
        tt: &Timetable,
        key: &TripMatchKey<'_>,
        origin_cluster: Option<ClusterIdx>,
        dest_cluster: Option<ClusterIdx>,
    ) -> Vec<TripMatch> {
        let tol = key.tolerance_sec.max(0);
        let center_min = key.sched_epoch_sec.div_euclid(60);
        let min_span = (tol.saturating_add(59) / 60).saturating_add(1);
        let Some(((tier, _diff), raw_matches)) =
            self.collect_best_matches(tt, key, tol, center_min, min_span)
        else {
            return Vec::new();
        };
        if raw_matches.len() <= 1 {
            return raw_matches.into_iter().map(|(m, _)| m).collect();
        }

        // Filter tied candidates that contradict a known origin or destination.
        let survivors: Vec<(TripMatch, i64)> = raw_matches
            .into_iter()
            .filter(|&(m, _)| {
                let stops = tt.stops_of_trip(m.trip_idx);
                if stops.is_empty() || m.stop_pos >= stops.len() {
                    return false;
                }
                let ok_origin = origin_cluster.is_none_or(|o| {
                    stops
                        .get(..=m.stop_pos)
                        .is_some_and(|sl| sl.iter().any(|&s| tt.cluster_of(s) == Some(o)))
                });
                let ok_dest = dest_cluster.is_none_or(|d| {
                    stops
                        .get(m.stop_pos..)
                        .is_some_and(|sl| sl.iter().any(|&s| tt.cluster_of(s) == Some(d)))
                });
                ok_origin && ok_dest
            })
            .collect();

        if survivors.len() == 1 {
            return survivors.into_iter().map(|(m, _)| m).collect();
        }
        if survivors.is_empty() || tier > 5 {
            return Vec::new();
        }

        // Fan out only to true cross-feed/cross-agency duplicates at the exact
        // same scheduled timestamp and traveling in the same direction.
        let Some(&(_, first_sched)) = survivors.first() else {
            return Vec::new();
        };
        let mut seen_sources: Vec<(rtr_timetable::FeedIdx, Option<&str>)> =
            Vec::with_capacity(survivors.len());
        let need_adjacent_check = match key.event_kind {
            TripEventKind::Departure => dest_cluster.is_none(),
            TripEventKind::Arrival => origin_cluster.is_none(),
        };
        let mut common_adj: Option<Option<ClusterIdx>> = None;

        for &(m, sched_sec) in &survivors {
            if sched_sec != first_sched {
                return Vec::new();
            }
            let Some(tr) = tt.trip(m.trip_idx) else {
                return Vec::new();
            };
            let Some(line) = tt.line(tr.line) else {
                return Vec::new();
            };
            let src = (line.feed, line.agency.as_ref().map(|a| a.as_str()));
            if seen_sources.contains(&src) {
                return Vec::new();
            }
            seen_sources.push(src);

            if need_adjacent_check {
                let stops = tt.stops_of_trip(m.trip_idx);
                let adj_stop = match key.event_kind {
                    TripEventKind::Departure => stops.get(m.stop_pos.saturating_add(1)),
                    TripEventKind::Arrival => {
                        m.stop_pos.checked_sub(1).and_then(|idx| stops.get(idx))
                    }
                };
                let adj_cluster = adj_stop.and_then(|&s| tt.cluster_of(s));
                match common_adj {
                    None => {
                        if adj_cluster.is_none() {
                            return Vec::new();
                        }
                        common_adj = Some(adj_cluster);
                    }
                    Some(prev) if prev != adj_cluster => return Vec::new(),
                    Some(_) => {}
                }
            }
        }

        survivors.into_iter().map(|(m, _)| m).collect()
    }

    fn collect_best_matches(
        &self,
        tt: &Timetable,
        key: &TripMatchKey<'_>,
        tol: i64,
        center_min: i64,
        min_span: i64,
    ) -> Option<BestMatchSet> {
        let norm_cat = normalize_train_category(key.category);
        let norm_fam = train_category_family(&norm_cat);
        let norm_num = key.train_number.and_then(normalize_train_number);
        let norm_line = key
            .line_name
            .map(normalize_line_name)
            .filter(|s| !s.is_empty());
        // Companion key when OpenBoards splits category and numeric line
        // (e.g. category="RE", line_name="7" -> "RE7", or "14a" -> "RE14A").
        let norm_cat_line = norm_line.as_deref().and_then(|nl| {
            (!norm_cat.is_empty() && nl.as_bytes().first().is_some_and(u8::is_ascii_digit))
                .then(|| format!("{norm_cat}{nl}"))
        });
        // Family inferred directly from `line_name` so dual-branded RE/IC trains
        // (e.g. Gäubahn OpenBoards category="RE", line="IC87") still match
        // static `IC 87` on exact normalized line name.
        let line_fam = key
            .line_name
            .and_then(infer_category_from_line_name)
            .map(|c| train_category_family(&c));

        let map = match key.event_kind {
            TripEventKind::Departure => &self.by_cluster_dep_min,
            TripEventKind::Arrival => &self.by_cluster_arr_min,
        };

        // Rank tuple: (tier, time_diff_sec). Lower is better.
        let mut best_rank: Option<(u8, i64)> = None;
        let mut best_matches: Vec<(TripMatch, i64)> = Vec::new();

        for dm in -min_span..=min_span {
            let Some(bucket) = map.get(&(key.cluster, center_min + dm)) else {
                continue;
            };
            for &(tidx, pos_u32) in bucket {
                let pos = pos_u32 as usize;
                let (Some(tr), Some(st)) = (tt.trip(tidx), tt.stop_time(tidx, pos)) else {
                    continue;
                };
                let Some(line) = tt.line(tr.line) else {
                    continue;
                };
                let sched_sec = match key.event_kind {
                    TripEventKind::Departure => st.dep.get(),
                    TripEventKind::Arrival => st.arr.get(),
                };
                let diff = sched_sec.abs_diff(key.sched_epoch_sec);
                let Ok(diff_i64) = i64::try_from(diff) else {
                    continue;
                };
                if diff_i64 > tol {
                    continue;
                }

                let tr_cat = normalize_train_category(&line.service_class);
                let tr_fam = train_category_family(&tr_cat);
                let tr_num = normalize_train_number(&tr.short_name);
                let tr_line = normalize_line_name(&line.short_name);
                let tr_short = normalize_line_name(&tr.short_name);

                let num_match = norm_num.is_some() && norm_num == tr_num;
                let exact_cat = !norm_cat.is_empty() && norm_cat == tr_cat;
                let fam_match = norm_fam != "OTHER" && norm_fam == tr_fam;
                let line_match = norm_line
                    .as_deref()
                    .is_some_and(|nl| nl == tr_line || nl == tr_short)
                    || norm_cat_line
                        .as_deref()
                        .is_some_and(|cl| cl == tr_line || cl == tr_short);
                let date_match = key.service_date.is_none_or(|d| tr.service_date == d);

                let line_fam_match = line_fam.is_some_and(|lf| lf != "OTHER" && lf == tr_fam);
                let tier = if num_match && exact_cat && date_match {
                    0u8
                } else if num_match && exact_cat {
                    1u8
                } else if num_match && fam_match && date_match {
                    2u8
                } else if num_match && fam_match {
                    3u8
                } else if line_match && (exact_cat || fam_match || line_fam_match) && date_match {
                    4u8
                } else if line_match && (exact_cat || fam_match || line_fam_match) {
                    5u8
                } else if num_match && date_match {
                    6u8
                } else {
                    continue;
                };

                let cand = TripMatch {
                    trip_idx: tidx,
                    stop_pos: pos,
                };
                let rank = (tier, diff_i64);
                match best_rank {
                    None => {
                        best_rank = Some(rank);
                        best_matches.clear();
                        best_matches.push((cand, sched_sec));
                    }
                    Some(cur) if rank < cur => {
                        best_rank = Some(rank);
                        best_matches.clear();
                        best_matches.push((cand, sched_sec));
                    }
                    Some(cur) if rank == cur => {
                        if !best_matches.iter().any(|&(m, _)| m == cand) {
                            best_matches.push((cand, sched_sec));
                        }
                    }
                    Some(_) => {}
                }
            }
        }

        best_rank.map(|r| (r, best_matches))
    }

    /// Fallback multi-stop matcher for opaque GTFS feeds (such as `gtfs.de`
    /// `fv_free.zip`, which lacks `trip_short_name` and stores line numbers
    /// rather than train numbers).
    ///
    /// Matches candidates that share a compatible category family and hit at
    /// least two resolved calls in monotonic `stop_pos` order within
    /// `± tolerance_sec`. Returns `Some(tidx)` **only** when a single trip is
    /// strictly unique at the maximum matched-call count (never guesses ties).
    pub fn match_by_stops(
        &self,
        tt: &Timetable,
        calls: &[(ClusterIdx, TripEventKind, EpochSec)],
        category: &str,
        tolerance_sec: i64,
    ) -> Option<TripIdx> {
        if calls.len() < 2 || tolerance_sec < 0 {
            return None;
        }
        let norm_cat = normalize_train_category(category);
        let norm_fam = train_category_family(&norm_cat);
        if norm_cat.is_empty() && norm_fam == "OTHER" {
            return None;
        }
        let min_span = (tolerance_sec.saturating_add(59) / 60).saturating_add(1);

        // Map TripIdx -> Vec<(call_idx, best_stop_pos, best_diff_i64)> (at most one per call).
        let mut by_trip: HashMap<TripIdx, Vec<(usize, u32, i64)>> = HashMap::new();
        for (call_idx, &(cluster, kind, aimed_ts)) in calls.iter().enumerate() {
            let center_min = aimed_ts.get().div_euclid(60);
            let map = match kind {
                TripEventKind::Departure => &self.by_cluster_dep_min,
                TripEventKind::Arrival => &self.by_cluster_arr_min,
            };
            for dm in -min_span..=min_span {
                let Some(bucket) = map.get(&(cluster, center_min + dm)) else {
                    continue;
                };
                for &(tidx, pos_u32) in bucket {
                    let pos = pos_u32 as usize;
                    let (Some(tr), Some(st)) = (tt.trip(tidx), tt.stop_time(tidx, pos)) else {
                        continue;
                    };
                    let Some(line) = tt.line(tr.line) else {
                        continue;
                    };
                    if !categories_compatible(&norm_cat, norm_fam, &line.service_class) {
                        continue;
                    }
                    let sched_sec = match kind {
                        TripEventKind::Departure => st.dep.get(),
                        TripEventKind::Arrival => st.arr.get(),
                    };
                    let Ok(diff_i64) = i64::try_from(sched_sec.abs_diff(aimed_ts.get())) else {
                        continue;
                    };
                    if diff_i64 > tolerance_sec {
                        continue;
                    }
                    let entries = by_trip.entry(tidx).or_default();
                    if let Some(existing) = entries.iter_mut().find(|(ci, _, _)| *ci == call_idx) {
                        if diff_i64 < existing.2 {
                            existing.1 = pos_u32;
                            existing.2 = diff_i64;
                        }
                    } else {
                        entries.push((call_idx, pos_u32, diff_i64));
                    }
                }
            }
        }

        // Rank: (chain_len DESC, exact_cat_mismatch ASC, total_diff_sec ASC).
        // Exact ties across all three still drop to `None` (never guesses).
        let mut best_rank: Option<(usize, bool, std::cmp::Reverse<i64>)> = None;
        let mut best_trip: Option<TripIdx> = None;
        let mut tied = false;

        for (tidx, hits) in by_trip {
            if hits.len() < 2 {
                continue;
            }
            // Longest non-decreasing `stop_pos` chain preserves chronological order.
            let chain_len = longest_nondecreasing_pos_chain(&hits);
            if chain_len < 2 {
                continue;
            }
            let exact_cat_mismatch =
                tt.trip(tidx)
                    .and_then(|tr| tt.line(tr.line))
                    .is_none_or(|line| {
                        let tr_cat = normalize_train_category(&line.service_class);
                        norm_cat.is_empty() || norm_cat != tr_cat
                    });
            let total_diff_sec: i64 = hits
                .iter()
                .fold(0i64, |acc, &(_, _, d)| acc.saturating_add(d));
            let rank = (
                chain_len,
                !exact_cat_mismatch,
                std::cmp::Reverse(total_diff_sec),
            );
            match best_rank {
                None => {
                    best_rank = Some(rank);
                    best_trip = Some(tidx);
                    tied = false;
                }
                Some(cur) => match rank.cmp(&cur) {
                    std::cmp::Ordering::Greater => {
                        best_rank = Some(rank);
                        best_trip = Some(tidx);
                        tied = false;
                    }
                    std::cmp::Ordering::Equal => {
                        tied = true;
                    }
                    std::cmp::Ordering::Less => {}
                },
            }
        }

        if tied { None } else { best_trip }
    }

    /// Category-agnostic stop-sequence fingerprint matcher.
    ///
    /// Matches RT journeys primarily by ordered monotonic
    /// `(cluster_idx, event_kind, sched_time)` calls within `±tolerance_sec`,
    /// demoting service category / operator codes to tie-breakers (eliminating
    /// hardcoded `"FV"` retries and operator allowlists).
    ///
    /// Requires `>= 3` monotonic matched calls when category does not match the
    /// trip's family (or `>= 2` when category/family matches). Drops exact ties
    /// on `(chain_len, cat_tier, total_diff_sec)` to `None` (never guesses).
    pub fn match_by_stop_fingerprint(
        &self,
        tt: &Timetable,
        calls: &[(ClusterIdx, TripEventKind, EpochSec)],
        preferred_category: &str,
        tolerance_sec: i64,
    ) -> Option<TripIdx> {
        if calls.len() < 2 || tolerance_sec < 0 {
            return None;
        }
        let norm_cat = normalize_train_category(preferred_category);
        let norm_fam = train_category_family(&norm_cat);
        let min_span = (tolerance_sec.saturating_add(59) / 60).saturating_add(1);

        let mut by_trip: HashMap<TripIdx, Vec<(usize, u32, i64)>> = HashMap::new();
        for (call_idx, &(cluster, kind, aimed_ts)) in calls.iter().enumerate() {
            let center_min = aimed_ts.get().div_euclid(60);
            let map = match kind {
                TripEventKind::Departure => &self.by_cluster_dep_min,
                TripEventKind::Arrival => &self.by_cluster_arr_min,
            };
            for dm in -min_span..=min_span {
                let Some(bucket) = map.get(&(cluster, center_min + dm)) else {
                    continue;
                };
                for &(tidx, pos_u32) in bucket {
                    let Some(st) = tt.stop_time(tidx, pos_u32 as usize) else {
                        continue;
                    };
                    let sched_sec = match kind {
                        TripEventKind::Departure => st.dep.get(),
                        TripEventKind::Arrival => st.arr.get(),
                    };
                    let Ok(diff_i64) = i64::try_from(sched_sec.abs_diff(aimed_ts.get())) else {
                        continue;
                    };
                    if diff_i64 > tolerance_sec {
                        continue;
                    }
                    let entries = by_trip.entry(tidx).or_default();
                    if let Some(existing) = entries.iter_mut().find(|(ci, _, _)| *ci == call_idx) {
                        if diff_i64 < existing.2 {
                            existing.1 = pos_u32;
                            existing.2 = diff_i64;
                        }
                    } else {
                        entries.push((call_idx, pos_u32, diff_i64));
                    }
                }
            }
        }

        // Rank: (chain_len DESC, cat_tier ASC [0=exact, 1=family, 2=other], total_diff_sec ASC).
        let mut best_rank: Option<(usize, std::cmp::Reverse<u8>, std::cmp::Reverse<i64>)> = None;
        let mut best_trip: Option<TripIdx> = None;
        let mut tied = false;

        for (tidx, hits) in by_trip {
            if hits.len() < 2 {
                continue;
            }
            let chain_len = longest_nondecreasing_pos_chain(&hits);
            if chain_len < 2 {
                continue;
            }
            let tr_cls = tt
                .trip(tidx)
                .and_then(|tr| tt.line(tr.line))
                .map(|l| l.service_class.as_str())
                .unwrap_or("");
            let tr_cat = normalize_train_category(tr_cls);
            let cat_tier: u8 = if !norm_cat.is_empty() && norm_cat == tr_cat {
                0
            } else if !norm_cat.is_empty() && categories_compatible(&norm_cat, norm_fam, tr_cls) {
                1
            } else {
                2
            };
            // Cross-category fallback requires >= 3 monotonic calls unless the
            // timetable uses the generic opaque `"FV"` LD bucket for a HS/IC query.
            let is_opaque_fv_ld = tr_cat == "FV" && matches!(norm_fam, "HS" | "IC");
            if cat_tier == 2 && !is_opaque_fv_ld && chain_len < 3 {
                continue;
            }
            let total_diff_sec: i64 = hits
                .iter()
                .fold(0i64, |acc, &(_, _, d)| acc.saturating_add(d));
            let rank = (
                chain_len,
                std::cmp::Reverse(cat_tier),
                std::cmp::Reverse(total_diff_sec),
            );
            match best_rank {
                None => {
                    best_rank = Some(rank);
                    best_trip = Some(tidx);
                    tied = false;
                }
                Some(cur) => match rank.cmp(&cur) {
                    std::cmp::Ordering::Greater => {
                        best_rank = Some(rank);
                        best_trip = Some(tidx);
                        tied = false;
                    }
                    std::cmp::Ordering::Equal => {
                        tied = true;
                    }
                    std::cmp::Ordering::Less => {}
                },
            }
        }

        if tied { None } else { best_trip }
    }

    /// Fallback single-stop matcher for board APIs (such as DB OpenBoards on
    /// opaque `gtfs.de` `fv_free.zip`) when `match_trip` misses because the
    /// timetable lacks `trip_short_name`.
    ///
    /// Requires at least one resolved endpoint (`origin_cluster` or
    /// `dest_cluster`) and a compatible category family. Prefers exact
    /// `(stops[0] == origin, stops[last] == dest)` over sub-path endpoint
    /// containment (`origin_pos <= pos <= dest_pos`). Returns `Some(tidx)`
    /// **only** when the best matching tier has a strict unique candidate.
    #[allow(clippy::too_many_arguments)]
    pub fn match_by_single_stop_and_endpoints(
        &self,
        tt: &Timetable,
        cluster: ClusterIdx,
        kind: TripEventKind,
        aimed_ts: EpochSec,
        category: &str,
        origin_cluster: Option<ClusterIdx>,
        dest_cluster: Option<ClusterIdx>,
        tolerance_sec: i64,
    ) -> Option<TripIdx> {
        if (origin_cluster.is_none() && dest_cluster.is_none()) || tolerance_sec < 0 {
            return None;
        }
        let norm_cat = normalize_train_category(category);
        let norm_fam = train_category_family(&norm_cat);
        if norm_cat.is_empty() && norm_fam == "OTHER" {
            return None;
        }
        let min_span = (tolerance_sec.saturating_add(59) / 60).saturating_add(1);
        let center_min = aimed_ts.get().div_euclid(60);
        let map = match kind {
            TripEventKind::Departure => &self.by_cluster_dep_min,
            TripEventKind::Arrival => &self.by_cluster_arr_min,
        };

        // Rank: (endpoint_tier: 0 = exact first/last, 1 = sub-path containment,
        //        exact_cat_mismatch: false = exact category match, true = family-only,
        //        diff_i64: closer scheduled timestamp breaks remaining ties).
        let mut best_rank: Option<(u8, bool, i64)> = None;
        let mut best_trip: Option<TripIdx> = None;
        let mut tied = false;

        for dm in -min_span..=min_span {
            let Some(bucket) = map.get(&(cluster, center_min + dm)) else {
                continue;
            };
            for &(tidx, pos_u32) in bucket {
                let pos = pos_u32 as usize;
                let (Some(tr), Some(st)) = (tt.trip(tidx), tt.stop_time(tidx, pos)) else {
                    continue;
                };
                let Some(line) = tt.line(tr.line) else {
                    continue;
                };
                if !categories_compatible(&norm_cat, norm_fam, &line.service_class) {
                    continue;
                }
                let sched_sec = match kind {
                    TripEventKind::Departure => st.dep.get(),
                    TripEventKind::Arrival => st.arr.get(),
                };
                let Ok(diff_i64) = i64::try_from(sched_sec.abs_diff(aimed_ts.get())) else {
                    continue;
                };
                if diff_i64 > tolerance_sec {
                    continue;
                }

                let stops = tt.stops_of_trip(tidx);
                if stops.is_empty() {
                    continue;
                }
                let exact_origin = origin_cluster.is_none_or(|o| {
                    stops
                        .first()
                        .and_then(|&s| tt.cluster_of(s))
                        .is_some_and(|c| c == o)
                });
                let exact_dest = dest_cluster.is_none_or(|d| {
                    stops
                        .last()
                        .and_then(|&s| tt.cluster_of(s))
                        .is_some_and(|c| c == d)
                });
                let tier = if exact_origin && exact_dest {
                    0u8
                } else {
                    let sub_origin = origin_cluster.is_none_or(|o| {
                        stops
                            .get(..=pos)
                            .is_some_and(|sl| sl.iter().any(|&s| tt.cluster_of(s) == Some(o)))
                    });
                    let sub_dest = dest_cluster.is_none_or(|d| {
                        stops
                            .get(pos..)
                            .is_some_and(|sl| sl.iter().any(|&s| tt.cluster_of(s) == Some(d)))
                    });
                    if sub_origin && sub_dest {
                        1u8
                    } else {
                        continue;
                    }
                };

                let tr_cat = normalize_train_category(&line.service_class);
                let exact_cat_mismatch = norm_cat.is_empty() || norm_cat != tr_cat;
                // When only one endpoint is provided, disallow family-only
                // cross-brand matches (e.g. `RJX` hijacking `ICE` at the same
                // departure minute). Opaque `"FV"` retries have `norm_cat == "FV"`
                // so `exact_cat_mismatch` is already `false`.
                if (origin_cluster.is_none() || dest_cluster.is_none()) && exact_cat_mismatch {
                    continue;
                }
                let rank = (tier, exact_cat_mismatch, diff_i64);
                match best_rank {
                    None => {
                        best_rank = Some(rank);
                        best_trip = Some(tidx);
                        tied = false;
                    }
                    Some(cur) if rank < cur => {
                        best_rank = Some(rank);
                        best_trip = Some(tidx);
                        tied = false;
                    }
                    Some(cur) if rank == cur => {
                        if best_trip != Some(tidx) {
                            tied = true;
                        }
                    }
                    Some(_) => {}
                }
            }
        }

        if tied { None } else { best_trip }
    }

    /// Finds the stop position on `tidx` matching `cluster` and `aimed_ts`
    /// within `± tolerance_sec`.
    pub fn find_stop_pos_near(
        &self,
        tt: &Timetable,
        tidx: TripIdx,
        cluster: ClusterIdx,
        kind: TripEventKind,
        aimed_ts: EpochSec,
        tolerance_sec: i64,
    ) -> Option<usize> {
        if tolerance_sec < 0 {
            return None;
        }
        let stops = tt.stops_of_trip(tidx);
        let times = tt.stop_times_of_trip(tidx);
        let mut best: Option<(i64, usize)> = None;
        for (pos, (&sidx, st)) in stops.iter().zip(times.iter()).enumerate() {
            if tt.cluster_of(sidx) != Some(cluster) {
                continue;
            }
            let sched_sec = match kind {
                TripEventKind::Departure => st.dep.get(),
                TripEventKind::Arrival => st.arr.get(),
            };
            let Ok(diff_i64) = i64::try_from(sched_sec.abs_diff(aimed_ts.get())) else {
                continue;
            };
            if diff_i64 <= tolerance_sec && best.is_none_or(|(bd, _)| diff_i64 < bd) {
                best = Some((diff_i64, pos));
            }
        }
        best.map(|(_, pos)| pos)
    }
}

/// Formats a live numeric long-distance train number override for `TripRt`.
///
/// Only accepts `HS`/`IC` category families and ASCII-digit train numbers
/// (leading zeros stripped). When the matched static `Line::service_class` is
/// opaque `"FV"` (e.g. `WS` for WESTbahn or numeric TGV routes), formats as
/// `"<CAT> <NUM>"` so the API displays `"WB 965"` rather than `"FV 965"`.
pub fn format_fv_train_number_override(
    category: &str,
    raw_num: &str,
    trip_service_class: &str,
) -> Option<String> {
    if !matches!(train_category_family(category), "HS" | "IC") {
        return None;
    }
    let trimmed = raw_num.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let norm = trimmed.trim_start_matches('0');
    let clean_num = if norm.is_empty() { "0" } else { norm };
    if trip_service_class.eq_ignore_ascii_case("FV") {
        Some(format!(
            "{} {clean_num}",
            normalize_train_category(category)
        ))
    } else {
        Some(clean_num.to_string())
    }
}

fn categories_compatible(norm_cat: &str, norm_fam: &str, tr_service_class: &str) -> bool {
    let tr_cat = normalize_train_category(tr_service_class);
    let tr_fam = train_category_family(&tr_cat);
    if norm_fam != "OTHER" {
        norm_fam == tr_fam
    } else {
        !norm_cat.is_empty() && norm_cat == tr_cat
    }
}

fn longest_nondecreasing_pos_chain(hits: &[(usize, u32, i64)]) -> usize {
    let n = hits.len();
    if n == 0 {
        return 0;
    }
    let mut dp = vec![1usize; n];
    let mut best = 1usize;
    for i in 0..n {
        let Some(&(_, pos_i, _)) = hits.get(i) else {
            continue;
        };
        let mut cur = 1usize;
        for j in 0..i {
            let Some(&(_, pos_j, _)) = hits.get(j) else {
                continue;
            };
            if pos_j <= pos_i
                && let Some(&dp_j) = dp.get(j)
            {
                cur = cur.max(dp_j.saturating_add(1));
            }
        }
        if let Some(slot) = dp.get_mut(i) {
            *slot = cur;
        }
        best = best.max(cur);
    }
    best
}

/// One deterministic row in the offline `eva <-> ifopt <-> gtfs_parent`
/// canonical station crosswalk table.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(
    any(feature = "http", feature = "openboards", feature = "eu-xml"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct CanonicalStationRow {
    pub eva: Option<String>,
    pub ifopt: Option<String>,
    pub gtfs_parent: String,
    pub name: String,
    pub lat: f64,
    pub lon: f64,
    pub method: String,
}

/// Offline deterministic builder producing canonical `eva <-> ifopt <-> gtfs_parent`
/// rows for every cluster in `tt`, joining strictly by IFOPT, EVA, or tight
/// `(lat, lon) + normalized name` (never `uic`).
pub fn build_canonical_station_crosswalk(
    tt: &Timetable,
    cw: &StationCrosswalk,
    max_geo_match_m: f64,
) -> Vec<CanonicalStationRow> {
    let resolver = TieredStopResolver::build_with_radius(tt, max_geo_match_m);
    let mut best_by_cluster: BTreeMap<ClusterIdx, (u8, f64, String, String, Option<String>)> =
        BTreeMap::new();

    for (eva, lat, lon, name, ifopt_opt) in cw.iter_all_stations() {
        let outcome = resolver.resolve(Some(eva), ifopt_opt, Some(name), Some((lat, lon)), cw);
        let StopResolveOutcome::Resolved { cluster, tier, .. } = outcome else {
            continue;
        };
        let (tier_rank, method) = match tier {
            StopResolveTier::ExactIfopt => (0u8, "ifopt_exact"),
            StopResolveTier::ExactEva => (1u8, "eva_exact"),
            StopResolveTier::PrefixIfopt => (2u8, "ifopt_prefix"),
            StopResolveTier::GeoName => (3u8, "geo_name"),
        };
        let dist = tt
            .cluster(cluster)
            .map_or(f64::MAX, |c| haversine_m(c.lat, c.lon, lat, lon));
        let replace = match best_by_cluster.get(&cluster) {
            None => true,
            Some(&(prev_rank, prev_d, _, _, _)) => (tier_rank, dist) < (prev_rank, prev_d),
        };
        if replace {
            best_by_cluster.insert(
                cluster,
                (
                    tier_rank,
                    dist,
                    eva.to_string(),
                    method.to_string(),
                    ifopt_opt.map(ToString::to_string),
                ),
            );
        }
    }

    let mut rows = Vec::with_capacity(tt.clusters().len());
    for (ci, cl) in tt.clusters().iter().enumerate() {
        let cidx = ClusterIdx(ci as u32);
        let gtfs_ifopt = cl.members.iter().find_map(|&sidx| {
            tt.stop(sidx)
                .and_then(|s| s.global_ref.as_deref())
                .and_then(ifopt_station_prefix)
        });
        let (eva, method, cw_ifopt) = match best_by_cluster.get(&cidx) {
            Some((_, _, e, m, i)) => (Some(e.clone()), m.clone(), i.clone()),
            None => (None, "unmatched".to_string(), None),
        };
        let ifopt = gtfs_ifopt.or(cw_ifopt);
        rows.push(CanonicalStationRow {
            eva,
            ifopt,
            gtfs_parent: cl.id.to_string(),
            name: cl.name.clone(),
            lat: cl.lat,
            lon: cl.lon,
            method,
        });
    }
    rows.sort_by(|a, b| a.gtfs_parent.cmp(&b.gtfs_parent));
    rows
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use chrono::NaiveDate;
    use rtr_core::{
        ClusterEpoch, FeedId, LevelTag, OpenLicense, RouteId, SchedEpoch, StopId, TripId, TzId,
    };
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
    };

    fn make_test_tt(delfi_ids: bool) -> (Timetable, NaiveDate, TripIdx, TripIdx) {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new(if delfi_ids { "delfi" } else { "fv_free" }).unwrap(),
                if delfi_ids {
                    OpenLicense::CcBySa4
                } else {
                    OpenLicense::CcBy4
                },
                None,
                "ab".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let ffm = b
            .add_stop(RawStop {
                feed,
                id: StopId::new(if delfi_ids {
                    "de:06412:10:15:3"
                } else {
                    "3mnt"
                })
                .unwrap(),
                name: "Frankfurt (Main) Hbf".into(),
                lat: 50.107149,
                lon: 8.663785,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: if delfi_ids { Some("8".into()) } else { None },
                global_ref: if delfi_ids {
                    Some("8000105".into())
                } else {
                    None
                },
            })
            .unwrap();
        let mannheim = b
            .add_stop(RawStop {
                feed,
                id: StopId::new(if delfi_ids {
                    "de:08222:2417:1:2"
                } else {
                    "2ok"
                })
                .unwrap(),
                name: "Mannheim Hbf".into(),
                lat: 49.479354,
                lon: 8.468921,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: if delfi_ids { Some("2".into()) } else { None },
                global_ref: if delfi_ids {
                    Some("5400019".into())
                } else {
                    None
                },
            })
            .unwrap();

        let re_line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("R_RE60").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "RE 60".into(),
                long_name: String::new(),
                route_type: 106,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        let ice_line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("R_ICE2804").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "ICE 2804".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();

        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let re_id = TripId::new("T_RE").unwrap();
        let ice_id = TripId::new("T_ICE").unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: re_line,
            id: re_id.clone(),
            service_date: d,
            short_name: "4681".into(),
            headsign: "Mannheim".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    ffm,
                    StopTime {
                        arr: SchedEpoch::from_utc(1_766_518_440), // 2026-12-23T19:34:00Z
                        dep: SchedEpoch::from_utc(1_766_518_440),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    mannheim,
                    StopTime {
                        arr: SchedEpoch::from_utc(1_766_522_000),
                        dep: SchedEpoch::from_utc(1_766_522_000),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: ice_line,
            id: ice_id.clone(),
            service_date: d,
            short_name: "ICE 2804".into(),
            headsign: "Köln".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    ffm,
                    StopTime {
                        arr: SchedEpoch::from_utc(1_766_516_880), // 2026-12-23T19:08:00Z
                        dep: SchedEpoch::from_utc(1_766_516_880),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    mannheim,
                    StopTime {
                        arr: SchedEpoch::from_utc(1_766_519_000),
                        dep: SchedEpoch::from_utc(1_766_519_000),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let t_re = tt.trip_idx(&re_id, d).unwrap();
        let t_ice = tt.trip_idx(&ice_id, d).unwrap();
        (tt, d, t_re, t_ice)
    }

    #[test]
    fn platform_cleaning_and_base_normalization() {
        assert_eq!(clean_platform_label(Some(" 7 A ")), Some("7 A".into()));
        assert_eq!(clean_platform_label(Some("de:07334:35001:4:2")), None);
        assert_eq!(clean_platform_label(Some("ch:1:sloid:90:0:1")), None);
        assert_eq!(clean_platform_label(Some("at:49:123:0")), None);
        assert_eq!(clean_platform_label(Some("4:2")), Some("4:2".into()));
        assert_eq!(clean_platform_label(Some("   ")), None);
        assert_eq!(normalize_platform_base("6D-F"), "6");
        assert_eq!(normalize_platform_base(" 7 A "), "7");
        assert_eq!(normalize_platform_base("Gleis 101a-c"), "101");
        assert_eq!(normalize_platform_base("Gl. 12B"), "12");
        assert_eq!(normalize_platform_base("4"), "4");
        assert_eq!(normalize_platform_base("S1"), "S1");
        assert_eq!(normalize_platform_base("Bus"), "BUS");
        // IFOPT quay vs station-level IFOPT + _G suffix
        assert_eq!(normalize_platform_base("de:08111:6118:0:101"), "101");
        assert_eq!(normalize_platform_base("de:08111:6118:0:101_G"), "101");
        assert_eq!(normalize_platform_base("de:07334:35001:4:2"), "2");
        assert_eq!(normalize_platform_base("de:08111:6115"), "");
        assert_eq!(normalize_platform_base("de:08111:6115_G"), "");
        assert_eq!(normalize_platform_base("de:08111:6115:1"), "");
        assert_eq!(normalize_platform_base("ch:1:sloid:90"), "");
        assert_eq!(normalize_platform_base("ch:1:sloid:90:0:1"), "1");
        // <island>:<track>
        assert_eq!(normalize_platform_base("4:2"), "2");
        assert_eq!(normalize_platform_base("1:15"), "15");
        assert_eq!(normalize_platform_base("8:15a"), "15");
        assert_eq!(normalize_platform_base("4:2_G"), "2");
        assert_eq!(normalize_platform_base("Gleis 4:2"), "2");
    }

    #[test]
    fn ifopt_eva_and_foreign_ref_helpers() {
        assert_eq!(
            normalize_ifopt_ref("DE:06412:10_G"),
            Some("de:06412:10".into())
        );
        assert_eq!(
            ifopt_station_prefix("de:06412:10:15:3"),
            Some("de:06412:10".into())
        );
        // Swiss SLOID keeps 4th segment so Basel Bad Bf never collides with other CH stations.
        assert_eq!(
            ifopt_station_prefix("ch:1:sloid:90"),
            Some("ch:1:sloid:90".into())
        );
        assert_eq!(
            ifopt_station_prefix("ch:1:sloid:90:0:1"),
            Some("ch:1:sloid:90".into())
        );
        assert_ne!(
            ifopt_station_prefix("ch:1:sloid:3000"),
            ifopt_station_prefix("ch:1:sloid:90")
        );
        assert_eq!(ifopt_station_prefix("ch:1:sloid"), None);
        assert_eq!(normalize_eva_ref("000005400019"), Some("5400019".into()));
        assert!(is_foreign_stop_ref("at:49:123:0"));
        assert!(is_foreign_stop_ref("ch:23000:8500010"));
        assert!(is_foreign_stop_ref("000008100009"));
        assert!(!is_foreign_stop_ref("de:06412:10_G"));
        assert!(!is_foreign_stop_ref("8000105"));
    }

    #[test]
    fn delfi_exact_ifopt_and_zero_padded_eva_resolve() {
        let (tt, _, _, _) = make_test_tt(true);
        let cw = StationCrosswalk::empty();
        let res = TieredStopResolver::build(&tt, &cw);

        let r1 = res.resolve(None, Some("de:06412:10:15:3_G"), None, None, &cw);
        assert!(matches!(
            r1,
            StopResolveOutcome::Resolved {
                stop: Some(_),
                tier: StopResolveTier::ExactIfopt,
                ..
            }
        ));

        let r2 = res.resolve(Some("000005400019"), None, None, None, &cw);
        assert!(matches!(
            r2,
            StopResolveOutcome::Resolved {
                stop: Some(_),
                tier: StopResolveTier::ExactEva,
                ..
            }
        ));

        let r3 = res.resolve(None, Some("at:49:999:0"), None, None, &cw);
        assert_eq!(r3, StopResolveOutcome::ForeignSkipped);
    }

    #[test]
    fn fv_free_geo_name_fallback_and_trip_matcher_cross_match() {
        let (tt, _d, t_re, t_ice) = make_test_tt(false);
        let mut cw = StationCrosswalk::empty();
        cw.parse_stations_csv_db_id(
            "name;uic;db_id;latitude;longitude\n\"Frankfurt (Main) Hbf\";8011160;8000105;50.10715;8.66379\n",
        )
        .unwrap();
        assert!(cw.hub("8000105").is_none());
        assert!(cw.station_coords("8000105").is_some());
        assert!(
            cw.station_coords("8011160").is_none(),
            "must never join on uic"
        );

        let res = TieredStopResolver::build(&tt, &cw);
        let resolved = res.resolve(Some("8000105"), None, Some("Frankfurt(Main)Hbf"), None, &cw);
        let StopResolveOutcome::Resolved { cluster, tier, .. } = resolved else {
            panic!("expected geo-name match, got {resolved:?}");
        };
        assert_eq!(tier, StopResolveTier::GeoName);

        let matcher = TripMatcher::build(&tt);
        // Overnight UTC match with RB cross-matching RE (+60s tolerance).
        let next_day = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();
        let m_re = matcher
            .match_trip(
                &tt,
                &TripMatchKey {
                    service_date: Some(next_day),
                    category: "RB",
                    train_number: Some("4681"),
                    line_name: Some("RE60"),
                    cluster,
                    sched_epoch_sec: 1_766_518_440 + 60,
                    event_kind: TripEventKind::Departure,
                    tolerance_sec: 120,
                },
            )
            .unwrap();
        assert_eq!(m_re.trip_idx, t_re);
        assert_eq!(m_re.stop_pos, 0);

        // LD brand cross-match: ECE 2804 matches ICE 2804.
        let m_ice = matcher
            .match_trip(
                &tt,
                &TripMatchKey {
                    service_date: Some(next_day),
                    category: "ECE",
                    train_number: Some("2804"),
                    line_name: None,
                    cluster,
                    sched_epoch_sec: 1_766_516_880,
                    event_kind: TripEventKind::Departure,
                    tolerance_sec: 120,
                },
            )
            .unwrap();
        assert_eq!(m_ice.trip_idx, t_ice);
    }

    #[cfg(any(feature = "http", feature = "openboards", feature = "eu-xml"))]
    #[test]
    fn loads_hub_catalog_and_learns_missing_ifopt_prefixes() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/openboards_hubs.json");
        let cw = StationCrosswalk::load_hubs_json_file(&path).unwrap();
        assert_eq!(cw.hub_count(), 63);
        assert_eq!(cw.tier_hubs(1).len(), 25);
        assert_eq!(cw.tier_hubs(2).len(), 38);
        assert!(cw.hubs().all(|h| h.ifopt_prefix.is_some()));
        // Verify Swiss SLOID 4-segment isolation on the real catalog.
        assert_eq!(cw.eva_for_ifopt("ch:1:sloid:90"), Some("8000026"));
        assert_eq!(cw.eva_for_ifopt("ch:1:sloid:3000"), None);

        // Verify learn_ifopt_prefix fills missing entries once and preserves existing ones.
        let mut cw_inline = StationCrosswalk::from_hubs_json_str(
            r#"{"hubs":[{"eva":"8003368","name":"Köln Messe/Deutz","lat":50.9408,"lon":6.975,"tier":1}]}"#,
        )
        .unwrap();
        assert!(cw_inline.station_ifopt_prefix("8003368").is_none());
        assert!(cw_inline.learn_ifopt_prefix("8003368", "de:05315:11101:2:4"));
        assert_eq!(
            cw_inline.station_ifopt_prefix("8003368"),
            Some("de:05315:11101")
        );
        assert!(!cw_inline.learn_ifopt_prefix("8003368", "de:05315:11101:2:9"));
    }

    #[cfg(any(feature = "http", feature = "openboards", feature = "eu-xml"))]
    #[test]
    fn ifopt_only_resolves_via_crosswalk_eva_for_ifopt_on_opaque_gtfs_de() {
        let (tt, _d, _t_re, _t_ice) = make_test_tt(false);
        let cw = StationCrosswalk::load_hubs_json_file(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/openboards_hubs.json"),
        )
        .unwrap();
        let res = TieredStopResolver::build(&tt, &cw);
        // No EVA, no name_hint, no lat_lon — only SIRI-style IFOPT with `_G` suffix.
        let out = res.resolve(None, Some("de:06412:10_G"), None, None, &cw);
        assert!(matches!(
            out,
            StopResolveOutcome::Resolved {
                tier: StopResolveTier::GeoName,
                ..
            }
        ));
    }

    #[test]
    fn rejects_stations_csv_without_db_id_and_mobilithek_parquet() {
        let mut cw = StationCrosswalk::empty();
        assert!(
            cw.parse_stations_csv_db_id("name,uic,lat,lon\nX,8011160,50.0,8.0\n")
                .is_err()
        );
        assert!(
            cw.load_stations_csv_db_id(Path::new("data/raw/mobilithek/foo.parquet"))
                .is_err()
        );
    }

    #[test]
    fn non_db_regional_operator_codes_and_parenthetical_lines_match_safely() {
        use rtr_core::{ClusterEpoch, LevelTag, OpenLicense, RouteId, TzId};
        use rtr_timetable::{RawLine, RawStop, RawTrip, StopTime, TimetableBuilder};

        let mut b =
            TimetableBuilder::new(ClusterEpoch(1), rtr_timetable::TransferPolicy::default());
        let rv = b
            .add_feed(
                FeedId::new("rv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "sha_rv".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let k_hbf = b
            .add_stop(RawStop {
                feed: rv,
                id: StopId::new("K_HBF").unwrap(),
                name: "Köln Hbf".into(),
                lat: 50.943029,
                lon: 6.958729,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let k_deutz = b
            .add_stop(RawStop {
                feed: rv,
                id: StopId::new("K_DZ").unwrap(),
                name: "Köln Messe/Deutz".into(),
                lat: 50.9408,
                lon: 6.9746,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let base = 1_798_102_000i64;
        let add_trip = |b: &mut TimetableBuilder, id: &str, cls: &str, ln: &str, offset: i64| {
            let l = b
                .add_line(RawLine {
                    feed: rv,
                    id: RouteId::new(format!("L_{id}")).unwrap(),
                    agency: None,
                    operator_uid: None,
                    agency_name: None,
                    short_name: ln.into(),
                    long_name: String::new(),
                    route_type: 109,
                    service_class: cls.into(),
                    is_long_distance: false,
                })
                .unwrap();
            b.add_trip(RawTrip {
                feed: rv,
                line_key: l,
                id: TripId::new(id).unwrap(),
                service_date: d,
                short_name: id.into(),
                headsign: "Dest".into(),
                direction_id: None,
                block_id: None,
                stop_times: vec![
                    (
                        k_hbf,
                        StopTime {
                            arr: SchedEpoch::from_utc(base + offset),
                            dep: SchedEpoch::from_utc(base + offset),
                            seq: 1,
                            pickup: true,
                            drop_off: false,
                        },
                    ),
                    (
                        k_deutz,
                        StopTime {
                            arr: SchedEpoch::from_utc(base + offset + 240),
                            dep: SchedEpoch::from_utc(base + offset + 240),
                            seq: 2,
                            pickup: false,
                            drop_off: true,
                        },
                    ),
                ],
            })
        };
        add_trip(&mut b, "3xd6", "RE", "RE1", 0);
        add_trip(&mut b, "g9x0", "RE", "RE7", 600);
        add_trip(&mut b, "p7yl", "RB", "RB26", 1200);
        add_trip(&mut b, "mx14", "MEX", "MEX14", 1800);
        add_trip(&mut b, "r14a", "RE", "RE14a", 2400);
        add_trip(&mut b, "fylh", "RE", "RE5", 3000);
        let tt = b.build().unwrap();
        let t_re1 = tt.trip_idx(&TripId::new("3xd6").unwrap(), d).unwrap();
        let t_re7 = tt.trip_idx(&TripId::new("g9x0").unwrap(), d).unwrap();
        let t_rb26 = tt.trip_idx(&TripId::new("p7yl").unwrap(), d).unwrap();
        let t_mex14 = tt.trip_idx(&TripId::new("mx14").unwrap(), d).unwrap();
        let t_re14a = tt.trip_idx(&TripId::new("r14a").unwrap(), d).unwrap();
        let cluster = tt.cluster_of(rtr_timetable::StopIdx(k_hbf)).unwrap();
        let matcher = TripMatcher::build(&tt);

        assert_eq!(normalize_line_name("RE 1 (RRX)"), "RE1");
        assert_eq!(
            infer_category_from_line_name("RE 1 (RRX)"),
            Some("RE".to_string())
        );
        assert_eq!(infer_category_from_line_name("123"), None);
        assert_eq!(train_category_family("NX"), "REG");
        assert_eq!(train_category_family("TR"), "REG");
        assert_eq!(train_category_family("TRI"), "REG");
        assert_eq!(train_category_family("REG"), "REG");

        // 1. NX "RE 1 (RRX)" matches rv_free "RE1" (different train number).
        let m1 = matcher
            .match_trip(
                &tt,
                &TripMatchKey {
                    service_date: Some(d),
                    category: "NX",
                    train_number: Some("99999"),
                    line_name: Some("RE 1 (RRX)"),
                    cluster,
                    sched_epoch_sec: base,
                    event_kind: TripEventKind::Departure,
                    tolerance_sec: 120,
                },
            )
            .unwrap();
        assert_eq!(m1.trip_idx, t_re1);

        // 2. category="RE" + bare numeric line_name="7" matches "RE7".
        let m7 = matcher
            .match_trip(
                &tt,
                &TripMatchKey {
                    service_date: Some(d),
                    category: "RE",
                    train_number: Some("88888"),
                    line_name: Some("7"),
                    cluster,
                    sched_epoch_sec: base + 600,
                    event_kind: TripEventKind::Departure,
                    tolerance_sec: 120,
                },
            )
            .unwrap();
        assert_eq!(m7.trip_idx, t_re7);

        // 3. TR "RB26" matches rv_free "RB26".
        let m26 = matcher
            .match_trip(
                &tt,
                &TripMatchKey {
                    service_date: Some(d),
                    category: "TR",
                    train_number: None,
                    line_name: Some("RB26"),
                    cluster,
                    sched_epoch_sec: base + 1200,
                    event_kind: TripEventKind::Departure,
                    tolerance_sec: 120,
                },
            )
            .unwrap();
        assert_eq!(m26.trip_idx, t_rb26);

        // 4. MEX14 and RE14a at Stuttgart.
        let m_mex14 = matcher
            .match_trip(
                &tt,
                &TripMatchKey {
                    service_date: Some(d),
                    category: "MEX",
                    train_number: None,
                    line_name: Some("14"),
                    cluster,
                    sched_epoch_sec: base + 1800,
                    event_kind: TripEventKind::Departure,
                    tolerance_sec: 120,
                },
            )
            .unwrap();
        assert_eq!(m_mex14.trip_idx, t_mex14);
        let m_re14a = matcher
            .match_trip(
                &tt,
                &TripMatchKey {
                    service_date: Some(d),
                    category: "RE",
                    train_number: None,
                    line_name: Some("RE 14a (SWEG)"),
                    cluster,
                    sched_epoch_sec: base + 2400,
                    event_kind: TripEventKind::Departure,
                    tolerance_sec: 120,
                },
            )
            .unwrap();
        assert_eq!(m_re14a.trip_idx, t_re14a);

        // 5. Negative guard: "RE1" must NOT match "RE5".
        let no_match = matcher.match_trip(
            &tt,
            &TripMatchKey {
                service_date: Some(d),
                category: "NX",
                train_number: None,
                line_name: Some("RE1"),
                cluster,
                sched_epoch_sec: base + 3000,
                event_kind: TripEventKind::Departure,
                tolerance_sec: 120,
            },
        );
        assert!(no_match.is_none());
    }

    #[test]
    fn stuttgart_arv_mex_leipzig_mds_sbahn_and_dual_branded_ic87_match_safely() {
        use rtr_core::{ClusterEpoch, LevelTag, OpenLicense, RouteId, TzId};
        use rtr_timetable::{RawLine, RawStop, RawTrip, StopTime, TimetableBuilder};

        let mut b =
            TimetableBuilder::new(ClusterEpoch(1), rtr_timetable::TransferPolicy::default());
        let rv = b
            .add_feed(
                FeedId::new("rv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "sha_rv2".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s_a = b
            .add_stop(RawStop {
                feed: rv,
                id: StopId::new("HUB_A").unwrap(),
                name: "Hub A".into(),
                lat: 48.784,
                lon: 9.182,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s_b = b
            .add_stop(RawStop {
                feed: rv,
                id: StopId::new("HUB_B").unwrap(),
                name: "Hub B".into(),
                lat: 48.8,
                lon: 9.2,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let base = 1_798_102_000i64;
        let add_trip = |b: &mut TimetableBuilder, id: &str, cls: &str, ln: &str, offset: i64| {
            let l = b
                .add_line(RawLine {
                    feed: rv,
                    id: RouteId::new(format!("L2_{id}")).unwrap(),
                    agency: None,
                    operator_uid: None,
                    agency_name: None,
                    short_name: ln.into(),
                    long_name: String::new(),
                    route_type: 109,
                    service_class: cls.into(),
                    is_long_distance: cls == "IC",
                })
                .unwrap();
            b.add_trip(RawTrip {
                feed: rv,
                line_key: l,
                id: TripId::new(id).unwrap(),
                service_date: d,
                short_name: id.into(),
                headsign: "Dest".into(),
                direction_id: None,
                block_id: None,
                stop_times: vec![
                    (
                        s_a,
                        StopTime {
                            arr: SchedEpoch::from_utc(base + offset),
                            dep: SchedEpoch::from_utc(base + offset),
                            seq: 1,
                            pickup: true,
                            drop_off: false,
                        },
                    ),
                    (
                        s_b,
                        StopTime {
                            arr: SchedEpoch::from_utc(base + offset + 300),
                            dep: SchedEpoch::from_utc(base + offset + 300),
                            seq: 2,
                            pickup: false,
                            drop_off: true,
                        },
                    ),
                ],
            });
        };
        add_trip(&mut b, "mex12", "MEX", "MEX12", 0);
        add_trip(&mut b, "mex13", "MEX", "MEX13", 600);
        add_trip(&mut b, "s5x", "S", "S5X", 1200);
        add_trip(&mut b, "s3", "S", "S3", 1800);
        add_trip(&mut b, "ic87", "IC", "IC 87", 2400);
        add_trip(&mut b, "ic55", "IC", "IC 55", 3000);
        let tt = b.build().unwrap();
        let cluster = tt.cluster_of(rtr_timetable::StopIdx(s_a)).unwrap();
        let matcher = TripMatcher::build(&tt);

        assert_eq!(normalize_train_category("MDS"), "S");
        assert_eq!(normalize_train_category("DRS"), "S");
        assert_eq!(train_category_family("ARV"), "REG");

        // 1. Stuttgart ARV MEX12 & MEX13.
        assert_eq!(
            matcher
                .match_trip(
                    &tt,
                    &TripMatchKey {
                        service_date: Some(d),
                        category: "ARV",
                        train_number: Some("19327"),
                        line_name: Some("MEX12"),
                        cluster,
                        sched_epoch_sec: base,
                        event_kind: TripEventKind::Departure,
                        tolerance_sec: 120,
                    },
                )
                .unwrap()
                .trip_idx,
            tt.trip_idx(&TripId::new("mex12").unwrap(), d).unwrap()
        );
        assert_eq!(
            matcher
                .match_trip(
                    &tt,
                    &TripMatchKey {
                        service_date: Some(d),
                        category: "ARV",
                        train_number: Some("19422"),
                        line_name: Some("MEX13"),
                        cluster,
                        sched_epoch_sec: base + 600,
                        event_kind: TripEventKind::Departure,
                        tolerance_sec: 120,
                    },
                )
                .unwrap()
                .trip_idx,
            tt.trip_idx(&TripId::new("mex13").unwrap(), d).unwrap()
        );

        // 2. Leipzig MDS S5X & DRS S3.
        assert_eq!(
            matcher
                .match_trip(
                    &tt,
                    &TripMatchKey {
                        service_date: Some(d),
                        category: "MDS",
                        train_number: Some("37513"),
                        line_name: Some("S5X"),
                        cluster,
                        sched_epoch_sec: base + 1200,
                        event_kind: TripEventKind::Departure,
                        tolerance_sec: 120,
                    },
                )
                .unwrap()
                .trip_idx,
            tt.trip_idx(&TripId::new("s5x").unwrap(), d).unwrap()
        );
        assert_eq!(
            matcher
                .match_trip(
                    &tt,
                    &TripMatchKey {
                        service_date: Some(d),
                        category: "DRS",
                        train_number: Some("37320"),
                        line_name: Some("S3"),
                        cluster,
                        sched_epoch_sec: base + 1800,
                        event_kind: TripEventKind::Departure,
                        tolerance_sec: 120,
                    },
                )
                .unwrap()
                .trip_idx,
            tt.trip_idx(&TripId::new("s3").unwrap(), d).unwrap()
        );

        // 3. Dual-branded Gäubahn OpenBoards category="RE", line="IC87" matches static "IC 87".
        assert_eq!(
            matcher
                .match_trip(
                    &tt,
                    &TripMatchKey {
                        service_date: Some(d),
                        category: "RE",
                        train_number: Some("50185"),
                        line_name: Some("IC87"),
                        cluster,
                        sched_epoch_sec: base + 2400,
                        event_kind: TripEventKind::Departure,
                        tolerance_sec: 120,
                    },
                )
                .unwrap()
                .trip_idx,
            tt.trip_idx(&TripId::new("ic87").unwrap(), d).unwrap()
        );

        // 4. Negative guard: category="RE", line="IC87" must NOT match "IC 55".
        assert!(
            matcher
                .match_trip(
                    &tt,
                    &TripMatchKey {
                        service_date: Some(d),
                        category: "RE",
                        train_number: Some("50185"),
                        line_name: Some("IC87"),
                        cluster,
                        sched_epoch_sec: base + 3000,
                        event_kind: TripEventKind::Departure,
                        tolerance_sec: 120,
                    },
                )
                .is_none()
        );
    }

    #[test]
    fn aachen_eur_tha_kassel_abr_re9_and_berlin_oe_re1_match_safely() {
        use rtr_core::{ClusterEpoch, LevelTag, OpenLicense, RouteId, TzId};
        use rtr_timetable::{RawLine, RawStop, RawTrip, StopTime, TimetableBuilder};

        let mut b =
            TimetableBuilder::new(ClusterEpoch(1), rtr_timetable::TransferPolicy::default());
        let fv = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "sha_fv3".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s_a = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("A_HBF").unwrap(),
                name: "Hub A".into(),
                lat: 50.7678,
                lon: 6.0915,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s_b = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("B_HBF").unwrap(),
                name: "Hub B".into(),
                lat: 50.8,
                lon: 6.1,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let base = 1_798_104_000i64;
        let add_trip =
            |b: &mut TimetableBuilder, id: &str, short: &str, cls: &str, ln: &str, off: i64| {
                let l = b
                    .add_line(RawLine {
                        feed: fv,
                        id: RouteId::new(format!("L3_{id}")).unwrap(),
                        agency: None,
                        operator_uid: None,
                        agency_name: None,
                        short_name: ln.into(),
                        long_name: String::new(),
                        route_type: 109,
                        service_class: cls.into(),
                        is_long_distance: cls == "THA",
                    })
                    .unwrap();
                b.add_trip(RawTrip {
                    feed: fv,
                    line_key: l,
                    id: TripId::new(id).unwrap(),
                    service_date: d,
                    short_name: short.into(),
                    headsign: "Dest".into(),
                    direction_id: None,
                    block_id: None,
                    stop_times: vec![
                        (
                            s_a,
                            StopTime {
                                arr: SchedEpoch::from_utc(base + off),
                                dep: SchedEpoch::from_utc(base + off),
                                seq: 1,
                                pickup: true,
                                drop_off: false,
                            },
                        ),
                        (
                            s_b,
                            StopTime {
                                arr: SchedEpoch::from_utc(base + off + 600),
                                dep: SchedEpoch::from_utc(base + off + 600),
                                seq: 2,
                                pickup: false,
                                drop_off: true,
                            },
                        ),
                    ],
                });
            };
        add_trip(&mut b, "tha9411", "THA 9411", "THA", "THA", 0);
        add_trip(&mut b, "re9", "re9", "RE", "RE9", 600);
        add_trip(&mut b, "re1", "re1", "RE", "RE1", 1200);
        add_trip(&mut b, "rb5", "rb5", "RB", "RB5", 1800);
        add_trip(&mut b, "tha9412", "THA 9412", "THA", "THA", 2400);
        let tt = b.build().unwrap();
        let cluster = tt.cluster_of(rtr_timetable::StopIdx(s_a)).unwrap();
        let matcher = TripMatcher::build(&tt);

        assert_eq!(train_category_family("EUR"), "IC");
        assert_eq!(train_category_family("ABR"), "REG");
        assert_eq!(train_category_family("OE"), "REG");

        // 1. Aachen OpenBoards EUR 9411 -> static THA 9411.
        assert_eq!(
            matcher
                .match_trip(
                    &tt,
                    &TripMatchKey {
                        service_date: Some(d),
                        category: "EUR",
                        train_number: Some("9411"),
                        line_name: None,
                        cluster,
                        sched_epoch_sec: base,
                        event_kind: TripEventKind::Departure,
                        tolerance_sec: 120,
                    },
                )
                .unwrap()
                .trip_idx,
            tt.trip_idx(&TripId::new("tha9411").unwrap(), d).unwrap()
        );
        // 2. Kassel OpenBoards ABR RE9, CAN RB5, Berlin OE RE1.
        assert_eq!(
            matcher
                .match_trip(
                    &tt,
                    &TripMatchKey {
                        service_date: Some(d),
                        category: "ABR",
                        train_number: Some("74709"),
                        line_name: Some("RE9"),
                        cluster,
                        sched_epoch_sec: base + 600,
                        event_kind: TripEventKind::Departure,
                        tolerance_sec: 120,
                    },
                )
                .unwrap()
                .trip_idx,
            tt.trip_idx(&TripId::new("re9").unwrap(), d).unwrap()
        );
        assert_eq!(
            matcher
                .match_trip(
                    &tt,
                    &TripMatchKey {
                        service_date: Some(d),
                        category: "OE",
                        train_number: Some("73726"),
                        line_name: Some("RE1"),
                        cluster,
                        sched_epoch_sec: base + 1200,
                        event_kind: TripEventKind::Departure,
                        tolerance_sec: 120,
                    },
                )
                .unwrap()
                .trip_idx,
            tt.trip_idx(&TripId::new("re1").unwrap(), d).unwrap()
        );
        assert_eq!(
            matcher
                .match_trip(
                    &tt,
                    &TripMatchKey {
                        service_date: Some(d),
                        category: "CAN",
                        train_number: Some("24216"),
                        line_name: Some("RB5"),
                        cluster,
                        sched_epoch_sec: base + 1800,
                        event_kind: TripEventKind::Departure,
                        tolerance_sec: 120,
                    },
                )
                .unwrap()
                .trip_idx,
            tt.trip_idx(&TripId::new("rb5").unwrap(), d).unwrap()
        );
        // 3. Negative guard: EUR 9411 must NOT match THA 9412.
        assert!(
            matcher
                .match_trip(
                    &tt,
                    &TripMatchKey {
                        service_date: Some(d),
                        category: "EUR",
                        train_number: Some("9411"),
                        line_name: None,
                        cluster,
                        sched_epoch_sec: base + 2400,
                        event_kind: TripEventKind::Departure,
                        tolerance_sec: 120,
                    },
                )
                .is_none()
        );
    }

    #[test]
    fn match_trip_duplicates_resolves_cross_feed_codeshare_and_dual_agency_ties() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed_fv = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "11".repeat(32),
            )
            .unwrap();
        let feed_rv = b
            .add_feed(
                FeedId::new("rv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "22".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let base = 1_798_103_760_i64; // 2026-12-24T10:16:00+01:00

        let mut add_s = |id: &str, name: &str, lat: f64, lon: f64| -> u32 {
            b.add_stop(RawStop {
                feed: feed_rv,
                id: StopId::new(id).unwrap(),
                name: name.into(),
                lat,
                lon,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap()
        };
        let stuttgart = add_s("8000096", "Stuttgart Hbf", 48.7840, 9.1816);
        let boeblingen = add_s("8001055", "Böblingen", 48.6873, 9.0040);
        let singen = add_s("8000073", "Singen(Hohentwiel)", 47.7590, 8.8410);
        let schaffhausen = add_s("8503424", "Schaffhausen", 47.6980, 8.6330);

        let berlin = add_s("8011160", "Berlin Hbf", 52.5255, 13.3695);
        let friedrich = add_s("8011306", "Berlin Friedrichstraße", 52.5202, 13.3869);
        let zoo = add_s("8010406", "Berlin Zoologischer Garten", 52.5070, 13.3324);
        let frankfurt_o = add_s("8010113", "Frankfurt (Oder)", 52.3365, 14.5466);
        let magdeburg = add_s("8010224", "Magdeburg Hbf", 52.1304, 11.6270);

        let mut add_l = |feed: rtr_timetable::FeedIdx,
                         id: &str,
                         agency: &str,
                         short: &str,
                         cls: &str,
                         ld: bool| {
            b.add_line(RawLine {
                feed,
                id: RouteId::new(id).unwrap(),
                agency: Some(rtr_core::AgencyId::new(agency).unwrap()),
                agency_name: None,
                operator_uid: None,
                short_name: short.into(),
                long_name: String::new(),
                route_type: 2,
                service_class: cls.into(),
                is_long_distance: ld,
            })
            .unwrap()
        };
        let l_ic87_fv = add_l(feed_fv, "3e", "5", "IC 87", "IC", true);
        let l_ic87_rv = add_l(feed_rv, "4h", "5", "IC87", "IC", true);
        let l_re1_odeg = add_l(feed_rv, "lt", "o", "RE1", "RE", false);
        let l_re1_oe = add_l(feed_rv, "p8", "3b", "RE1", "RE", false);
        let l_re8_odeg = add_l(feed_rv, "r8o", "o", "RE8", "RE", false);
        let l_re8_oe = add_l(feed_rv, "r8p", "3b", "RE8", "RE", false);
        let l_re2_dup = add_l(feed_rv, "gj", "v", "RE2", "RE", false);

        let mk_st = |t: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(t),
            dep: SchedEpoch::from_utc(t),
            seq,
            pickup: true,
            drop_off: true,
        };

        // 1. Stuttgart IC 87: fv_free (to Schaffhausen) + rv_free codeshare (to Singen).
        b.add_trip(RawTrip {
            feed: feed_fv,
            line_key: l_ic87_fv,
            id: TripId::new("163hf").unwrap(),
            service_date: d,
            short_name: String::new(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (stuttgart, mk_st(base, 0)),
                (boeblingen, mk_st(base + 1320, 1)),
                (singen, mk_st(base + 7740, 2)),
                (schaffhausen, mk_st(base + 8940, 3)),
            ],
        });
        b.add_trip(RawTrip {
            feed: feed_rv,
            line_key: l_ic87_rv,
            id: TripId::new("lwgn").unwrap(),
            service_date: d,
            short_name: String::new(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (stuttgart, mk_st(base, 0)),
                (boeblingen, mk_st(base + 1320, 1)),
                (singen, mk_st(base + 7740, 2)),
            ],
        });

        // 2. Berlin RE1: ODEG HAFAS + Ostdeutsche Eisenbahn GmbH at same exact second.
        for (id, line) in [("2cwd", l_re1_odeg), ("mw6r", l_re1_oe)] {
            b.add_trip(RawTrip {
                feed: feed_rv,
                line_key: line,
                id: TripId::new(id).unwrap(),
                service_date: d,
                short_name: String::new(),
                headsign: String::new(),
                direction_id: None,
                block_id: None,
                stop_times: vec![
                    (magdeburg, mk_st(base - 6420, 0)),
                    (berlin, mk_st(base, 1)),
                    (friedrich, mk_st(base + 300, 2)),
                    (frankfurt_o, mk_st(base + 3960, 3)),
                ],
            });
        }

        // 3. Negative guard A: opposite-direction distinct-agency RE8 at same second.
        b.add_trip(RawTrip {
            feed: feed_rv,
            line_key: l_re8_odeg,
            id: TripId::new("re8_east").unwrap(),
            service_date: d,
            short_name: String::new(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (zoo, mk_st(base - 300, 0)),
                (berlin, mk_st(base, 1)),
                (friedrich, mk_st(base + 300, 2)),
                (frankfurt_o, mk_st(base + 3600, 3)),
            ],
        });
        b.add_trip(RawTrip {
            feed: feed_rv,
            line_key: l_re8_oe,
            id: TripId::new("re8_west").unwrap(),
            service_date: d,
            short_name: String::new(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (frankfurt_o, mk_st(base - 3600, 0)),
                (friedrich, mk_st(base - 300, 1)),
                (berlin, mk_st(base, 2)),
                (zoo, mk_st(base + 300, 3)),
            ],
        });

        // 4. Negative guard B: same-(feed, agency) exact duplicate RE2 must stay rejected.
        for id in ["re2_dup1", "re2_dup2"] {
            b.add_trip(RawTrip {
                feed: feed_rv,
                line_key: l_re2_dup,
                id: TripId::new(id).unwrap(),
                service_date: d,
                short_name: String::new(),
                headsign: String::new(),
                direction_id: None,
                block_id: None,
                stop_times: vec![(berlin, mk_st(base, 0)), (friedrich, mk_st(base + 300, 1))],
            });
        }

        let tt = b.build().unwrap();
        let matcher = TripMatcher::build(&tt);
        let c_stu = tt.cluster_of(rtr_timetable::StopIdx(stuttgart)).unwrap();
        let c_sin = tt.cluster_of(rtr_timetable::StopIdx(singen)).unwrap();
        let c_bln = tt.cluster_of(rtr_timetable::StopIdx(berlin)).unwrap();
        let c_mag = tt.cluster_of(rtr_timetable::StopIdx(magdeburg)).unwrap();
        let c_ffo = tt.cluster_of(rtr_timetable::StopIdx(frankfurt_o)).unwrap();

        // IC 87: match_trip rejects tie, match_trip_duplicates returns both fv_free and rv_free.
        let ic87_key = TripMatchKey {
            service_date: Some(d),
            category: "RE",
            train_number: Some("50185"),
            line_name: Some("IC87"),
            cluster: c_stu,
            sched_epoch_sec: base,
            event_kind: TripEventKind::Departure,
            tolerance_sec: 120,
        };
        assert!(matcher.match_trip(&tt, &ic87_key).is_none());
        let ic87_dups = matcher.match_trip_duplicates(&tt, &ic87_key, Some(c_stu), Some(c_sin));
        let mut ic87_ids: Vec<&str> = ic87_dups
            .iter()
            .map(|m| tt.trip(m.trip_idx).unwrap().id.as_str())
            .collect();
        ic87_ids.sort_unstable();
        assert_eq!(ic87_ids, vec!["163hf", "lwgn"]);

        // Also works when dest_cluster is None because next stop (Böblingen) matches!
        let ic87_no_dest = matcher.match_trip_duplicates(&tt, &ic87_key, Some(c_stu), None);
        assert_eq!(ic87_no_dest.len(), 2);

        // Berlin RE1: both ODEG and Ostdeutsche Eisenbahn returned.
        let re1_key = TripMatchKey {
            service_date: Some(d),
            category: "OE",
            train_number: Some("73721"),
            line_name: Some("RE1"),
            cluster: c_bln,
            sched_epoch_sec: base,
            event_kind: TripEventKind::Departure,
            tolerance_sec: 120,
        };
        assert!(matcher.match_trip(&tt, &re1_key).is_none());
        let re1_dups = matcher.match_trip_duplicates(&tt, &re1_key, Some(c_mag), Some(c_ffo));
        let mut re1_ids: Vec<&str> = re1_dups
            .iter()
            .map(|m| tt.trip(m.trip_idx).unwrap().id.as_str())
            .collect();
        re1_ids.sort_unstable();
        assert_eq!(re1_ids, vec!["2cwd", "mw6r"]);

        // Opposite-direction RE8: missing endpoints rejected; known dest returns unique winner.
        let re8_key = TripMatchKey {
            service_date: Some(d),
            category: "OE",
            train_number: Some("99999"),
            line_name: Some("RE8"),
            cluster: c_bln,
            sched_epoch_sec: base,
            event_kind: TripEventKind::Departure,
            tolerance_sec: 120,
        };
        assert!(
            matcher
                .match_trip_duplicates(&tt, &re8_key, None, None)
                .is_empty()
        );
        let re8_east = matcher.match_trip_duplicates(&tt, &re8_key, None, Some(c_ffo));
        assert_eq!(re8_east.len(), 1);
        assert_eq!(
            tt.trip(re8_east.first().unwrap().trip_idx)
                .unwrap()
                .id
                .as_str(),
            "re8_east"
        );

        // Same-(feed, agency) duplicate RE2 stays rejected.
        let re2_key = TripMatchKey {
            service_date: Some(d),
            category: "RE",
            train_number: Some("18515"),
            line_name: Some("RE2"),
            cluster: c_bln,
            sched_epoch_sec: base,
            event_kind: TripEventKind::Departure,
            tolerance_sec: 120,
        };
        assert!(
            matcher
                .match_trip_duplicates(&tt, &re2_key, Some(c_bln), None)
                .is_empty()
        );
    }

    #[test]
    fn match_by_single_stop_prefers_exact_category_over_family_tie() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "66".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let base = 1_798_105_920_i64; // 2026-12-24T10:52:00+01:00

        let mut add_s = |id: &str, name: &str, lat: f64, lon: f64| -> u32 {
            b.add_stop(RawStop {
                feed,
                id: StopId::new(id).unwrap(),
                name: name.into(),
                lat,
                lon,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap()
        };
        let muc = add_s("8000261", "München Hbf", 48.1402, 11.5583);
        let lindau = add_s("8003693", "Lindau-Reutin", 47.5529, 9.6960);
        let essen = add_s("8000098", "Essen Hbf", 51.4514, 7.0148);
        let mk_st = |t: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(t),
            dep: SchedEpoch::from_utc(t),
            seq,
            pickup: true,
            drop_off: true,
        };
        let l_ece = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ece88").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ECE 88".into(),
                long_name: String::new(),
                route_type: 2,
                service_class: "ECE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let l_ice = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ice40").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ICE 40".into(),
                long_name: String::new(),
                route_type: 2,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        for (id, lk, dest) in [("j7m2", l_ece, lindau), ("syhs", l_ice, essen)] {
            b.add_trip(RawTrip {
                feed,
                line_key: lk,
                id: TripId::new(id).unwrap(),
                service_date: d,
                short_name: String::new(),
                headsign: String::new(),
                direction_id: None,
                block_id: None,
                stop_times: vec![(muc, mk_st(base, 0)), (dest, mk_st(base + 7200, 1))],
            });
        }
        let tt = b.build().unwrap();
        let matcher = TripMatcher::build(&tt);
        let c_muc = tt.cluster_of(rtr_timetable::StopIdx(muc)).unwrap();
        // Foreign dest (Zürich HB) yields dest_cluster=None; exact ECE beats family-only ICE.
        let hit = matcher.match_by_single_stop_and_endpoints(
            &tt,
            c_muc,
            TripEventKind::Departure,
            EpochSec::new(base),
            "ECE",
            Some(c_muc),
            None,
            120,
        );
        assert_eq!(hit, tt.trip_idx(&TripId::new("j7m2").unwrap(), d));
    }

    #[test]
    fn match_by_single_stop_prefers_closer_timestamp_when_tier_and_cat_tie() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "88".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let base = 1_798_105_920_i64;
        let muc = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8000261").unwrap(),
                name: "München Hbf".into(),
                lat: 48.1402,
                lon: 11.5583,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let dest = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8000284").unwrap(),
                name: "Nürnberg Hbf".into(),
                lat: 49.4456,
                lon: 11.0829,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let l_ice = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ice25").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ICE 25".into(),
                long_name: String::new(),
                route_type: 2,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        for (id, off) in [("exact", 0i64), ("offset59", 59i64)] {
            b.add_trip(RawTrip {
                feed,
                line_key: l_ice,
                id: TripId::new(id).unwrap(),
                service_date: d,
                short_name: String::new(),
                headsign: String::new(),
                direction_id: None,
                block_id: None,
                stop_times: vec![
                    (
                        muc,
                        StopTime {
                            arr: SchedEpoch::from_utc(base + off),
                            dep: SchedEpoch::from_utc(base + off),
                            seq: 0,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                    (
                        dest,
                        StopTime {
                            arr: SchedEpoch::from_utc(base + off + 3600),
                            dep: SchedEpoch::from_utc(base + off + 3600),
                            seq: 1,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                ],
            });
        }
        let tt = b.build().unwrap();
        let matcher = TripMatcher::build(&tt);
        let c_muc = tt.cluster_of(rtr_timetable::StopIdx(muc)).unwrap();
        let c_dest = tt.cluster_of(rtr_timetable::StopIdx(dest)).unwrap();
        assert_eq!(
            matcher.match_by_single_stop_and_endpoints(
                &tt,
                c_muc,
                TripEventKind::Departure,
                EpochSec::new(base),
                "ICE",
                Some(c_muc),
                Some(c_dest),
                120,
            ),
            tt.trip_idx(&TripId::new("exact").unwrap(), d)
        );
        // Stop-sequence fingerprint matcher also breaks equal-chain ties by exact category + diff_i64.
        assert_eq!(
            matcher.match_by_stops(
                &tt,
                &[
                    (c_muc, TripEventKind::Departure, EpochSec::new(base)),
                    (c_dest, TripEventKind::Arrival, EpochSec::new(base + 3600)),
                ],
                "ICE",
                120,
            ),
            tt.trip_idx(&TripId::new("exact").unwrap(), d)
        );
        // Shared FV train-number override formatter.
        assert_eq!(
            format_fv_train_number_override("ICE", "00593", "ICE"),
            Some("593".to_string())
        );
        assert_eq!(
            format_fv_train_number_override("WB", "0965", "FV"),
            Some("WB 965".to_string())
        );
        assert_eq!(format_fv_train_number_override("RE", "17631", "RE"), None);
    }

    #[test]
    fn stop_sequence_fingerprint_matches_opaque_fv_without_hardcoded_retry() {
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
        let s1 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("S1").unwrap(),
                name: "München Hbf".into(),
                lat: 48.1402,
                lon: 11.5583,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("11".into()),
                global_ref: Some("de:09162:100".into()),
            })
            .unwrap();
        let s2 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("S2").unwrap(),
                name: "Augsburg Hbf".into(),
                lat: 48.3654,
                lon: 10.8856,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("4".into()),
                global_ref: Some("de:09761:100".into()),
            })
            .unwrap();
        let s3 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("S3").unwrap(),
                name: "Stuttgart Hbf".into(),
                lat: 48.7840,
                lon: 9.1816,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("8".into()),
                global_ref: Some("de:08111:6115".into()),
            })
            .unwrap();
        // Opaque "FV" line (otherwise rejected by `categories_compatible` for "WB").
        let agency = rtr_core::AgencyId::new("WB").unwrap();
        let line_fv = b
            .add_line(RawLine {
                feed,
                id: rtr_core::RouteId::new("fv_90").unwrap(),
                agency: Some(agency.clone()),
                agency_name: Some("Westbahn".into()),
                operator_uid: Some(
                    rtr_core::OperatorUid::from_parts(&FeedId::new("fv_free").unwrap(), &agency)
                        .unwrap(),
                ),
                short_name: "90".into(),
                long_name: "Westbahn".into(),
                route_type: 101,
                service_class: "FV".into(),
                is_long_distance: true,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let base = d.and_hms_opt(10, 0, 0).unwrap().and_utc().timestamp();
        let mk_st = |arr: i64, dep: i64, seq: u32| rtr_timetable::StopTime {
            arr: rtr_core::SchedEpoch::from_utc(arr),
            dep: rtr_core::SchedEpoch::from_utc(dep),
            seq,
            pickup: true,
            drop_off: true,
        };
        b.add_trip(RawTrip {
            feed,
            id: TripId::new("wb_opaque").unwrap(),
            line_key: line_fv,
            service_date: d,
            short_name: String::new(),
            headsign: "Stuttgart".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (s1, mk_st(base, base, 1)),
                (s2, mk_st(base + 1800, base + 1920, 2)),
                (s3, mk_st(base + 7200, base + 7200, 3)),
            ],
        });
        let tt = b.build().unwrap();
        let matcher = TripMatcher::build(&tt);
        let c1 = tt.cluster_of(rtr_timetable::StopIdx(s1)).unwrap();
        let c2 = tt.cluster_of(rtr_timetable::StopIdx(s2)).unwrap();
        let c3 = tt.cluster_of(rtr_timetable::StopIdx(s3)).unwrap();
        let expected = tt.trip_idx(&TripId::new("wb_opaque").unwrap(), d);
        // 3-stop fingerprint matches opaque "FV" even when preferred category is "ICE" or "WB".
        assert_eq!(
            matcher.match_by_stop_fingerprint(
                &tt,
                &[
                    (c1, TripEventKind::Departure, EpochSec::new(base + 15)),
                    (c2, TripEventKind::Departure, EpochSec::new(base + 1910)),
                    (c3, TripEventKind::Arrival, EpochSec::new(base + 7210)),
                ],
                "WB",
                60,
            ),
            expected
        );
        // 2-stop cross-category urban-vs-FV call stays strictly rejected to prevent false positives.
        assert_eq!(
            matcher.match_by_stop_fingerprint(
                &tt,
                &[
                    (c1, TripEventKind::Departure, EpochSec::new(base)),
                    (c2, TripEventKind::Arrival, EpochSec::new(base + 1800)),
                ],
                "S",
                60,
            ),
            None
        );

        // Offline canonical station crosswalk builder emits deterministic sorted entries.
        let mut cw = StationCrosswalk::empty();
        cw.parse_stations_csv_db_id(
            "id;name;db_id;latitude;longitude\n1;München Hbf;8000261;48.1402;11.5583\n",
        )
        .unwrap();
        let rows = build_canonical_station_crosswalk(&tt, &cw, 500.0);
        assert_eq!(rows.len(), 3);
        let muc = rows.iter().find(|r| r.name == "München Hbf").unwrap();
        assert_eq!(muc.eva.as_deref(), Some("8000261"));
        assert_eq!(muc.ifopt.as_deref(), Some("de:09162:100"));
        assert!(muc.gtfs_parent.contains("S1"));

        // When GTFS stops lack `global_ref`, preserve `ifopt_prefix` from `StationCrosswalk`.
        let mut b2 = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed2 = b2
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz2 = TzId::new("Europe/Berlin").unwrap();
        b2.add_stop(RawStop {
            feed: feed2,
            id: StopId::new("MUC_NO_REF").unwrap(),
            name: "München Hbf".into(),
            lat: 48.1402,
            lon: 11.5583,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz2,
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        })
        .unwrap();
        let tt2 = b2.build().unwrap();
        let cw2 = StationCrosswalk::from_hubs_json_str(
            r#"{"hubs":[{"eva":"8000261","name":"München Hbf","lat":48.1402,"lon":11.5583,"tier":1,"hub_key":"muenchen","ifopt_prefix":"de:09162:100"}]}"#,
        )
        .unwrap();
        let rows2 = build_canonical_station_crosswalk(&tt2, &cw2, 500.0);
        assert_eq!(rows2.len(), 1);
        assert_eq!(
            rows2.first().unwrap().ifopt.as_deref(),
            Some("de:09162:100")
        );
    }

    #[test]
    fn single_stop_missing_endpoint_rejects_cross_brand_hs_hijack() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let muc = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("MUC").unwrap(),
                name: "München Hbf".into(),
                lat: 48.1402,
                lon: 11.5583,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let ham = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("HAM").unwrap(),
                name: "Hamburg-Altona".into(),
                lat: 53.552,
                lon: 9.935,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let l_ice = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ICE42").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ICE 42".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let dep_ts = 1_798_115_280i64; // 13:28 CET
        b.add_trip(RawTrip {
            feed,
            line_key: l_ice,
            id: TripId::new("tcce").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
            short_name: String::new(),
            headsign: "Hamburg-Altona".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    muc,
                    StopTime {
                        arr: SchedEpoch::from_utc(dep_ts),
                        dep: SchedEpoch::from_utc(dep_ts),
                        seq: 0,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    ham,
                    StopTime {
                        arr: SchedEpoch::from_utc(dep_ts + 20_000),
                        dep: SchedEpoch::from_utc(dep_ts + 20_000),
                        seq: 1,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let matcher = TripMatcher::build(&tt);
        let muc_cl = tt.cluster_of(StopIdx(muc)).unwrap();
        let ham_cl = tt.cluster_of(StopIdx(ham)).unwrap();

        // RJX 67 with unresolved foreign destination (None) must NOT hijack ICE 1072.
        assert_eq!(
            matcher.match_by_single_stop_and_endpoints(
                &tt,
                muc_cl,
                TripEventKind::Departure,
                EpochSec::new(dep_ts),
                "RJX",
                Some(muc_cl),
                None,
                180,
            ),
            None
        );
        // Exact ICE brand still matches cleanly when both endpoints resolve.
        assert!(
            matcher
                .match_by_single_stop_and_endpoints(
                    &tt,
                    muc_cl,
                    TripEventKind::Departure,
                    EpochSec::new(dep_ts),
                    "ICE",
                    Some(muc_cl),
                    Some(ham_cl),
                    180,
                )
                .is_some()
        );
    }
}
