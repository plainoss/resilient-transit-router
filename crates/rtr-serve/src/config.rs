//! Service configuration + static-config hashing (`--data-dir`).

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use rtr_core::sha256_hex;
use rtr_routing::{
    HubTransferRule, HubTransferRules, HubZonePairRule, PlatformLayoutsConfig, RoutingConfig,
    ValidityWindow, normalize_hub_name, normalize_platform_base,
};
use serde::{Deserialize, Serialize};

/// The four static configs stamped into every `ReplayManifest`
/// (plan §6: `transfer_times`, `systemanschluss_holds`, `hub_platforms`,
/// `calendar_ferien_de`).
pub const STATIC_CONFIG_NAMES: [&str; 4] = [
    "transfer_times",
    "systemanschluss_holds",
    "hub_platforms",
    "calendar_ferien_de",
];

/// Sentinel hash for a static config that is not present in `--data-dir`.
pub const ABSENT_HASH: &str = "absent";

/// Hard cap on `/api/route` window length (seconds).
pub const MAX_ROUTE_WINDOW_SEC: i64 = 48 * 3600;
/// Hard cap on `max_transfers`.
pub const MAX_TRANSFERS_CAP: u8 = 8;
/// Default rolling service-date lookahead (`[today, today+1, today+2]`).
pub const DEFAULT_SERVICE_DAYS_AHEAD: u32 = 2;
/// Maximum accepted `transfer_times.json` file size (16 MiB).
pub const MAX_TRANSFER_TIMES_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum accepted `platform_layouts.json` file size (16 MiB).
pub const MAX_PLATFORM_LAYOUTS_BYTES: u64 = 16 * 1024 * 1024;

/// Parametric fallback transfer walk model from `transfer_times.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParametricTransferDefaults {
    pub base_min: f64,
    pub detour_factor: f64,
    pub walk_speed_m_per_min: f64,
    pub level_penalty_min: f64,
    pub floor_ratio: f64,
}

/// Directed/undirected zone-pair transfer time override within a hub.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZonePairTransfer {
    pub from_zone: String,
    pub to_zone: String,
    pub walk_min: u32,
    pub floor_min: u32,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub valid_from: Option<String>,
    #[serde(default)]
    pub valid_until: Option<String>,
}

/// Per-hub transfer override entry from `transfer_times.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubTransferOverride {
    pub same_zone_min: u32,
    pub same_zone_floor_min: u32,
    #[serde(default)]
    pub zone_same_min: BTreeMap<String, [u32; 2]>,
    #[serde(default)]
    pub zone_pairs: Vec<ZonePairTransfer>,
    #[serde(default)]
    pub ifopt_prefixes: Vec<String>,
    #[serde(default)]
    pub evas: Vec<String>,
    #[serde(default)]
    pub valid_from: Option<String>,
    #[serde(default)]
    pub valid_until: Option<String>,
}

/// Transfer link between two distinct station keys (e.g. airport terminals).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrossKeyTwin {
    pub key_a: String,
    pub key_b: String,
    pub walk_min: u32,
    pub floor_min: u32,
    #[serde(default)]
    pub hub_label: Option<String>,
    #[serde(default)]
    pub label_a: Option<String>,
    #[serde(default)]
    pub label_b: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
}

/// Parsed `data/transfer_times.json` configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransferTimesConfig {
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parametric_defaults: Option<ParametricTransferDefaults>,
    #[serde(default)]
    pub hubs: BTreeMap<String, HubTransferOverride>,
    #[serde(default)]
    pub cross_key_twins: Vec<CrossKeyTwin>,
}

impl TransferTimesConfig {
    /// Number of configured hub override entries.
    pub fn hub_count(&self) -> usize {
        self.hubs.len()
    }

    /// Returns `same_zone_min * 60` (seconds) for the given hub key (normalized match).
    pub fn same_zone_override_sec(&self, hub_key: &str) -> Option<u32> {
        let key = normalize_hub_name(hub_key);
        self.hubs
            .iter()
            .find(|(k, _)| normalize_hub_name(k) == key)
            .map(|(_, h)| h.same_zone_min.saturating_mul(60))
    }

    /// Converts parsed `transfer_times.json` hub rules into normalized
    /// [`HubTransferRules`] for compilation against a [`rtr_timetable::Timetable`].
    pub fn to_hub_transfer_rules(&self) -> HubTransferRules {
        let mut out = HubTransferRules::new();
        for (hub_name, entry) in &self.hubs {
            let zone_same_sec: BTreeMap<String, (u32, u32)> = entry
                .zone_same_min
                .iter()
                .map(|(z, &[w, f])| {
                    (
                        z.trim().to_ascii_lowercase(),
                        (w.saturating_mul(60), f.saturating_mul(60)),
                    )
                })
                .collect();
            let zone_pairs: Vec<HubZonePairRule> = entry
                .zone_pairs
                .iter()
                .map(|zp| HubZonePairRule {
                    from_zone: zp.from_zone.trim().to_ascii_lowercase(),
                    to_zone: zp.to_zone.trim().to_ascii_lowercase(),
                    walk_sec: zp.walk_min.saturating_mul(60),
                    floor_sec: zp.floor_min.saturating_mul(60),
                    valid_from: zp.valid_from.clone(),
                    valid_until: zp.valid_until.clone(),
                })
                .collect();
            out.insert(
                hub_name,
                HubTransferRule {
                    same_zone_sec: entry.same_zone_min.saturating_mul(60),
                    same_zone_floor_sec: entry.same_zone_floor_min.saturating_mul(60),
                    zone_same_sec,
                    zone_pairs,
                    ifopt_prefixes: entry.ifopt_prefixes.clone(),
                    evas: entry.evas.clone(),
                    valid_from: entry.valid_from.clone(),
                    valid_until: entry.valid_until.clone(),
                },
            );
        }
        out
    }
}

/// Resolves the `transfer_times.json` path from an explicit override or by
/// auto-discovering `<data_dir>/transfer_times.json` when present.
pub fn resolve_transfer_times_path(
    explicit: Option<&Path>,
    data_dir: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    let candidate = data_dir?.join("transfer_times.json");
    candidate.is_file().then_some(candidate)
}

/// Reads and validates a `transfer_times.json` file with a size bound.
pub fn parse_transfer_times_json(path: &Path) -> Result<TransferTimesConfig, String> {
    let file = std::fs::File::open(path)
        .map_err(|e| format!("transfer_times unreadable: {}", e.kind()))?;
    let mut buf = Vec::new();
    file.take(MAX_TRANSFER_TIMES_BYTES.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("transfer_times read failed: {}", e.kind()))?;
    if (buf.len() as u64) > MAX_TRANSFER_TIMES_BYTES {
        return Err(format!(
            "transfer_times exceeds max size cap ({MAX_TRANSFER_TIMES_BYTES} bytes)"
        ));
    }
    let cfg: TransferTimesConfig =
        serde_json::from_slice(&buf).map_err(|e| format!("transfer_times invalid JSON: {e}"))?;
    for (hub, entry) in &cfg.hubs {
        ValidityWindow::parse(entry.valid_from.as_deref(), entry.valid_until.as_deref())
            .map_err(|e| format!("transfer_times hub '{hub}': {e}"))?;
        if entry.same_zone_floor_min > entry.same_zone_min {
            return Err(format!(
                "transfer_times hub '{hub}': same_zone_floor_min > same_zone_min"
            ));
        }
        for (zone, &[walk_min, floor_min]) in &entry.zone_same_min {
            if floor_min > walk_min {
                return Err(format!(
                    "transfer_times hub '{hub}' zone '{zone}': floor_min > walk_min"
                ));
            }
        }
        for zp in &entry.zone_pairs {
            ValidityWindow::parse(zp.valid_from.as_deref(), zp.valid_until.as_deref()).map_err(
                |e| {
                    format!(
                        "transfer_times hub '{hub}' pair '{}->{}': {e}",
                        zp.from_zone, zp.to_zone
                    )
                },
            )?;
            if zp.floor_min > zp.walk_min {
                return Err(format!(
                    "transfer_times hub '{hub}' pair '{}->{}': floor_min > walk_min",
                    zp.from_zone, zp.to_zone
                ));
            }
        }
    }
    for twin in &cfg.cross_key_twins {
        if twin.floor_min > twin.walk_min {
            return Err(format!(
                "transfer_times twin '{}<->{}': floor_min > walk_min",
                twin.key_a, twin.key_b
            ));
        }
    }
    Ok(cfg)
}

/// Resolves the `platform_layouts.json` path from an explicit override or by
/// auto-discovering `<data_dir>/platform_layouts.json` when present.
pub fn resolve_platform_layouts_path(
    explicit: Option<&Path>,
    data_dir: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    let candidate = data_dir?.join("platform_layouts.json");
    candidate.is_file().then_some(candidate)
}

/// Reads and validates a `platform_layouts.json` file with a 16 MiB size cap.
pub fn parse_platform_layouts_json(path: &Path) -> Result<PlatformLayoutsConfig, String> {
    let file = std::fs::File::open(path)
        .map_err(|e| format!("platform_layouts unreadable: {}", e.kind()))?;
    let mut buf = Vec::new();
    file.take(MAX_PLATFORM_LAYOUTS_BYTES.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("platform_layouts read failed: {}", e.kind()))?;
    if (buf.len() as u64) > MAX_PLATFORM_LAYOUTS_BYTES {
        return Err(format!(
            "platform_layouts exceeds max size cap ({MAX_PLATFORM_LAYOUTS_BYTES} bytes)"
        ));
    }
    let cfg: PlatformLayoutsConfig =
        serde_json::from_slice(&buf).map_err(|e| format!("platform_layouts invalid JSON: {e}"))?;
    cfg.validate()?;
    Ok(cfg)
}

/// Parses `hub_islands` (`hub_key -> (track_base -> island_group_id)`) from
/// `data/hub_platforms.json` content.
pub fn parse_hub_islands_json(
    raw_json: &str,
) -> Result<BTreeMap<String, BTreeMap<String, String>>, String> {
    #[derive(Deserialize)]
    struct HubIslandsDoc {
        #[serde(default)]
        hub_islands: BTreeMap<String, Vec<Vec<String>>>,
    }
    let doc: HubIslandsDoc =
        serde_json::from_str(raw_json).map_err(|e| format!("hub_platforms hub_islands: {e}"))?;
    let mut out = BTreeMap::new();
    for (hub, groups) in doc.hub_islands {
        let norm_hub = normalize_hub_name(&hub);
        if norm_hub.is_empty() {
            continue;
        }
        let mut map = BTreeMap::new();
        for group in groups {
            let clean_tracks: Vec<String> = group
                .iter()
                .map(|t| normalize_platform_base(t))
                .filter(|t| !t.is_empty())
                .collect();
            if clean_tracks.is_empty() {
                continue;
            }
            let group_id = clean_tracks.join("_");
            for tr in clean_tracks {
                map.insert(tr, group_id.clone());
            }
        }
        if !map.is_empty() {
            out.insert(norm_hub, map);
        }
    }
    Ok(out)
}

/// Default live inference horizon (36 h: 6 h near tier + far tier), mirrored from the control
/// plane's `--live-far-lookahead-secs`.
pub const DEFAULT_FORECAST_HORIZON_SEC: i64 = 36 * 3600;
/// Default multi-source RT merge strategy.
pub const DEFAULT_RT_MERGE_MODE: &str = "layered";
/// Default `FeedId` under which DB OpenBoards RT frames are recorded.
pub const DEFAULT_RT_OPENBOARDS_FEED_ID: &str = "openboards";
/// Default polling cadence for the optional `has-a.name` SIRI-ET lane (seconds).
pub const DEFAULT_RT_SIRI_POLL_SECS: u64 = 60;

/// Parsed multi-source RT merge strategy from [`ServeConfig::rt_merge_mode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RtMergeMode {
    /// Merge commercial-gated primary overlay on top of the open base overlay.
    Layered,
    /// Serve gated primary overlay when fresh; fall back to open base overlay.
    Failover,
    /// Serve commercial-gated primary overlay only (no open fallback).
    PrimaryOnly,
}

impl RtMergeMode {
    /// Parses `"layered" | "failover" | "primary-only"` (defaults to `Layered`).
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "failover" => Self::Failover,
            "primary-only" | "primary_only" => Self::PrimaryOnly,
            _ => Self::Layered,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Layered => "layered",
            Self::Failover => "failover",
            Self::PrimaryOnly => "primary-only",
        }
    }

    pub const fn from_code(code: u8) -> Self {
        match code {
            1 => Self::Failover,
            2 => Self::PrimaryOnly,
            _ => Self::Layered,
        }
    }

    pub const fn to_code(self) -> u8 {
        match self {
            Self::Layered => 0,
            Self::Failover => 1,
            Self::PrimaryOnly => 2,
        }
    }
}

/// Runtime configuration for [`crate::AppState`].
#[derive(Debug, Clone)]
pub struct ServeConfig {
    /// `monolith` | `control` | `edge` (informational; shown in `/admin/status`).
    pub role: String,
    /// Allow serving (flagged degraded) with no forecast at all. A *stale*
    /// forecast still fails `/readyz`.
    pub allow_no_forecast: bool,
    /// When true, `/readyz` fails (`missing_feed`) until an RT payload was seen
    /// and fails `rt_frozen` when its content hash stops changing.
    pub require_rt: bool,
    pub rt_freeze_threshold_sec: i64,
    /// Max in-flight `/api/route` computations (backpressure gate).
    pub max_concurrent_routes: usize,
    /// Max concurrent SSE subscribers on `GET /api/events` (503 when full).
    pub max_sse_clients: usize,
    /// Dedicated routing pool threads (`0` = auto).
    pub routing_threads: usize,
    pub routing: RoutingConfig,
    /// Directory holding the built SPA (`index.html`). Absent => API-only.
    pub web_dist: Option<PathBuf>,
    /// Optional bearer token required on admin routes.
    pub admin_token: Option<String>,
    pub audit_capacity: usize,
    pub static_config_hashes: Vec<(String, String)>,
    /// `FeedId` under which the polled RT frames are recorded.
    pub rt_feed_id: String,
    /// Rolling service-date lookahead in `Europe/Berlin` when explicit
    /// `service_dates` is empty (`2` => `[today, today+1, today+2]`, `0` => single-day).
    pub service_days_ahead: u32,
    /// Restrict static DB ingestion to rail modes when supported by the ingest layer.
    pub db_rail_only: bool,
    /// Restrict static GTFS ingestion to rail route types (`2` and `100..=117`).
    pub rail_only: bool,
    /// Allow discovering and ingesting a single unified GTFS zip when
    /// `fv_free.zip` and `rv_free.zip` are absent.
    pub single_gtfs_feed: bool,
    /// Optional explicit path to `transfer_times.json` (fallback auto-discovers
    /// `<data_dir>/transfer_times.json` if it exists).
    pub transfer_times_path: Option<PathBuf>,
    /// Optional explicit path to `platform_layouts.json` (fallback auto-discovers
    /// `<data_dir>/platform_layouts.json` if it exists).
    pub platform_layouts_path: Option<PathBuf>,
    /// Optional static data directory (`--data-dir`) for auto-discovering
    /// `platform_layouts.json`, `hub_platforms.json`, and `cross_border_stations.json`.
    pub data_dir: Option<PathBuf>,
    /// Optional explicit path to `calendar_ferien_de.json`.
    pub calendar_json_path: Option<PathBuf>,
    /// Optional fallback GTFS-RT feed URL.
    pub rt_fallback_url: Option<String>,
    /// Forward horizon (seconds) of the live ML inference window (`rtr --live-lookahead-secs`).
    /// Stop events later than `now + horizon` are never inferred, so the API uses it to tell
    /// "too early for a forecast" apart from "forecast missing".
    pub forecast_horizon_sec: i64,
    /// Enable the commercial-gated DB OpenBoards primary RT lane (default: `false`).
    pub rt_openboards_enabled: bool,
    /// Multi-source RT merge strategy: `"layered" | "failover" | "primary-only"`.
    pub rt_merge_mode: String,
    /// Allow commercial-gated OpenBoards features into ML (default: `false`).
    pub rt_openboards_allow_ml_features: bool,
    /// `FeedId` under which DB OpenBoards RT frames are recorded.
    pub rt_openboards_feed_id: String,
    /// Optional `has-a.name` SIRI-ET feed URL (`cc_by_4` open lane).
    pub rt_siri_url: Option<String>,
    /// Explicit host-scoped HTTP allowlist entry for SIRI (never a global TLS bypass).
    pub rt_siri_allow_http_host: Option<String>,
    /// Optional path to a full-span static GTFS zip or directory (e.g.
    /// `data/raw_delfi/delfi_static.zip`) backing lazy future-date routing.
    pub future_gtfs_path: Option<PathBuf>,
    /// Maximum number of materialized horizon days kept in LRU memory.
    pub horizon_cache_days: usize,
    /// Automatically build a compact `TemplateHorizon` from `--gtfs-dir` when
    /// `future_gtfs_path` is unset.
    pub enable_template_horizon: bool,
    /// Polling cadence for SIRI-ET in seconds.
    pub rt_siri_poll_secs: u64,
}

impl ServeConfig {
    /// Parses [`Self::rt_merge_mode`] into [`RtMergeMode`].
    pub fn merge_mode(&self) -> RtMergeMode {
        RtMergeMode::parse(&self.rt_merge_mode)
    }
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            role: "monolith".to_string(),
            allow_no_forecast: false,
            require_rt: false,
            rt_freeze_threshold_sec: rtr_ingest::DEFAULT_RT_FREEZE_THRESHOLD_SEC,
            max_concurrent_routes: 16,
            max_sse_clients: 256,
            routing_threads: 0,
            routing: RoutingConfig::default(),
            web_dist: None,
            admin_token: None,
            audit_capacity: crate::audit::DEFAULT_AUDIT_CAPACITY,
            static_config_hashes: static_config_hashes_absent(),
            rt_feed_id: "gtfs_rt".to_string(),
            service_days_ahead: DEFAULT_SERVICE_DAYS_AHEAD,
            db_rail_only: false,
            rail_only: false,
            single_gtfs_feed: false,
            transfer_times_path: None,
            platform_layouts_path: None,
            data_dir: None,
            calendar_json_path: None,
            rt_fallback_url: None,
            forecast_horizon_sec: DEFAULT_FORECAST_HORIZON_SEC,
            rt_openboards_enabled: false,
            rt_merge_mode: DEFAULT_RT_MERGE_MODE.to_string(),
            rt_openboards_allow_ml_features: false,
            rt_openboards_feed_id: DEFAULT_RT_OPENBOARDS_FEED_ID.to_string(),
            rt_siri_url: None,
            rt_siri_allow_http_host: None,
            future_gtfs_path: None,
            horizon_cache_days: crate::horizon::DEFAULT_HORIZON_CACHE_DAYS,
            enable_template_horizon: false,
            rt_siri_poll_secs: DEFAULT_RT_SIRI_POLL_SECS,
        }
    }
}

fn static_config_hashes_absent() -> Vec<(String, String)> {
    STATIC_CONFIG_NAMES
        .iter()
        .map(|n| ((*n).to_string(), ABSENT_HASH.to_string()))
        .collect()
}

/// Hashes `<data_dir>/<name>.json` for every static config (SHA-256 hex, or
/// [`ABSENT_HASH`] when the file/dir is missing or unreadable).
pub fn load_static_config_hashes(data_dir: Option<&Path>) -> Vec<(String, String)> {
    let Some(dir) = data_dir else {
        return static_config_hashes_absent();
    };
    STATIC_CONFIG_NAMES
        .iter()
        .map(|name| {
            let path = dir.join(format!("{name}.json"));
            let hash = std::fs::read(&path)
                .map(|bytes| sha256_hex(&bytes))
                .unwrap_or_else(|_| ABSENT_HASH.to_string());
            ((*name).to_string(), hash)
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn serve_config_defaults_are_backward_compatible() {
        let cfg = ServeConfig::default();
        assert_eq!(cfg.service_days_ahead, 2);
        assert!(!cfg.db_rail_only);
        assert!(!cfg.rail_only);
        assert!(!cfg.single_gtfs_feed);
        assert!(cfg.transfer_times_path.is_none());
        assert!(cfg.platform_layouts_path.is_none());
        assert!(cfg.data_dir.is_none());
        assert!(cfg.calendar_json_path.is_none());
        assert!(cfg.rt_fallback_url.is_none());
        assert!(!cfg.rt_openboards_enabled);
        assert_eq!(cfg.rt_merge_mode, "layered");
        assert_eq!(cfg.merge_mode(), RtMergeMode::Layered);
        assert!(!cfg.rt_openboards_allow_ml_features);
        assert_eq!(cfg.rt_openboards_feed_id, "openboards");
        assert!(cfg.rt_siri_url.is_none());
        assert!(cfg.rt_siri_allow_http_host.is_none());
        assert_eq!(cfg.rt_siri_poll_secs, 60);
    }

    #[test]
    fn rt_merge_mode_parses_supported_values() {
        assert_eq!(RtMergeMode::parse("layered"), RtMergeMode::Layered);
        assert_eq!(RtMergeMode::parse("FAILOVER"), RtMergeMode::Failover);
        assert_eq!(RtMergeMode::parse("primary-only"), RtMergeMode::PrimaryOnly);
        assert_eq!(RtMergeMode::parse("primary_only"), RtMergeMode::PrimaryOnly);
        assert_eq!(RtMergeMode::parse("unknown"), RtMergeMode::Layered);
        assert_eq!(RtMergeMode::PrimaryOnly.as_str(), "primary-only");
        assert_eq!(
            RtMergeMode::from_code(RtMergeMode::Failover.to_code()),
            RtMergeMode::Failover
        );
    }

    #[test]
    fn parse_transfer_times_json_reads_repo_file() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/transfer_times.json");
        let cfg = parse_transfer_times_json(&path).expect("repo transfer_times.json must parse");
        assert!(cfg.hub_count() >= 10);
        assert_eq!(cfg.same_zone_override_sec("Stuttgart Hbf"), Some(420));
        assert_eq!(cfg.same_zone_override_sec("nonexistent hbf"), None);
    }

    #[test]
    fn parse_transfer_times_json_rejects_inverted_floors() {
        let dir = std::env::temp_dir().join(format!(
            "rtr-serve-tt-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bad_cases = [
            r#"{"hubs":{"a":{"same_zone_min":3,"same_zone_floor_min":5}}}"#,
            r#"{"hubs":{"a":{"same_zone_min":5,"same_zone_floor_min":3,"zone_same_min":{"tief":[2,4]}}}}"#,
            r#"{"hubs":{"a":{"same_zone_min":5,"same_zone_floor_min":3,"zone_pairs":[{"from_zone":"a","to_zone":"b","walk_min":2,"floor_min":3}]}}}"#,
            r#"{"cross_key_twins":[{"key_a":"a","key_b":"b","walk_min":4,"floor_min":5}]}"#,
        ];
        for (idx, body) in bad_cases.iter().enumerate() {
            let p = dir.join(format!("bad_{idx}.json"));
            std::fs::write(&p, body).unwrap();
            assert!(
                parse_transfer_times_json(&p).is_err(),
                "expected error for case {idx}: {body}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_transfer_times_path_prefers_explicit_and_discovers_data_dir() {
        let dir = std::env::temp_dir().join(format!(
            "rtr-serve-tt-resolve-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let explicit = dir.join("custom.json");
        assert_eq!(
            resolve_transfer_times_path(Some(&explicit), Some(&dir)),
            Some(explicit.clone())
        );
        assert_eq!(resolve_transfer_times_path(None, Some(&dir)), None);
        let fallback = dir.join("transfer_times.json");
        std::fs::write(&fallback, "{}").unwrap();
        assert_eq!(
            resolve_transfer_times_path(None, Some(&dir)),
            Some(fallback)
        );
        assert_eq!(resolve_transfer_times_path(None, None), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_and_parse_platform_layouts_json_validates_bounds_and_caps() {
        let repo_pl =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/platform_layouts.json");
        let cfg = parse_platform_layouts_json(&repo_pl).expect("repo platform_layouts.json");
        assert!(cfg.stations.len() >= 37);

        let dir = std::env::temp_dir().join(format!(
            "rtr-serve-pl-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let explicit = dir.join("custom_pl.json");
        assert_eq!(
            resolve_platform_layouts_path(Some(&explicit), Some(&dir)),
            Some(explicit)
        );
        assert_eq!(resolve_platform_layouts_path(None, Some(&dir)), None);
        let auto = dir.join("platform_layouts.json");
        std::fs::write(&auto, "{}").unwrap();
        assert_eq!(resolve_platform_layouts_path(None, Some(&dir)), Some(auto));
        assert_eq!(resolve_platform_layouts_path(None, None), None);

        let bad_cases = [
            // length_m <= 0
            r#"{"stations":[{"name":"A","tracks":[{"track":"1","length_m":0.0}]}]}"#,
            // portal s_m > length_m
            r#"{"stations":[{"name":"A","tracks":[{"track":"1","length_m":100.0,"portals":[{"s_m":101.0,"kind":"Underpass"}]}]}]}"#,
            // ne5 s_m < 0
            r#"{"stations":[{"name":"A","tracks":[{"track":"1","length_m":100.0,"ne5_boards":[{"s_m":-1.0,"toward_increasing_s":true}]}]}]}"#,
            // sector start >= end
            r#"{"stations":[{"name":"A","tracks":[{"track":"1","length_m":100.0,"sectors":[{"label":"A","s_start_m":50.0,"s_end_m":50.0}]}]}]}"#,
            // axis_bearing_deg == 360.0 (must be < 360.0)
            r#"{"stations":[{"name":"A","tracks":[{"track":"1","length_m":100.0,"axis_bearing_deg":360.0}]}]}"#,
            // valid_from > valid_until
            r#"{"stations":[{"name":"A","valid_from":"2028-01","valid_until":"2027-12","tracks":[{"track":"1","length_m":100.0}]}]}"#,
        ];
        for (idx, body) in bad_cases.iter().enumerate() {
            let p = dir.join(format!("bad_pl_{idx}.json"));
            std::fs::write(&p, body).unwrap();
            assert!(
                parse_platform_layouts_json(&p).is_err(),
                "expected validation failure for case {idx}"
            );
        }

        // Enforce 16 MiB size cap.
        let oversized = dir.join("oversized_pl.json");
        let f = std::fs::File::create(&oversized).unwrap();
        f.set_len(MAX_PLATFORM_LAYOUTS_BYTES + 1).unwrap();
        let err = parse_platform_layouts_json(&oversized).unwrap_err();
        assert!(err.contains("max size cap"), "unexpected err: {err}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
