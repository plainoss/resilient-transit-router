//! Service configuration + static-config hashing (`--data-dir`).

use std::path::{Path, PathBuf};

use rtr_core::sha256_hex;
use rtr_routing::RoutingConfig;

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
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            role: "monolith".to_string(),
            allow_no_forecast: false,
            require_rt: false,
            rt_freeze_threshold_sec: rtr_ingest::DEFAULT_RT_FREEZE_THRESHOLD_SEC,
            max_concurrent_routes: 16,
            routing_threads: 0,
            routing: RoutingConfig::default(),
            web_dist: None,
            admin_token: None,
            audit_capacity: crate::audit::DEFAULT_AUDIT_CAPACITY,
            static_config_hashes: static_config_hashes_absent(),
            rt_feed_id: "gtfs_rt".to_string(),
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
