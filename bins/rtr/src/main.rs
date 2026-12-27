#![forbid(unsafe_code)]
//! Unified Resilient Transit Router binary (`--role monolith | control | edge`).
//!
//! Wires `rtr-serve` (public + admin HTTP), the static GTFS pair loader
//! (`--gtfs-dir`), the optional local GTFS-RT poller (`--rt-file`), static
//! config hashing (`--data-dir`), the audit bus (`--audit-jsonl`), and under
//! `--features control` conditional-GET HTTP GTFS-RT polling (`--rt-url`,
//! `--rt-etag-file`), the `rtr-ml` `.rtrm` v2 inference worker, `HourlyWal`,
//! and `rtr-archive` Bronze `zstd` archiver.
//!
//! Feature split: `--no-default-features --features edge` compiles **without**
//! `rtr-archive`, `rtr-ml`, `rtr-ingest/http` (and therefore `zstd-sys` /
//! `reqwest`). Roles `monolith` / `control` are rejected at startup by an
//! edge-only build.

#[cfg(feature = "control")]
mod control;
#[cfg(feature = "control")]
mod http_rt;
#[cfg(feature = "control")]
mod openboards_rt;
#[cfg(feature = "control")]
mod siri_rt;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use chrono::NaiveDate;
use clap::{Parser, ValueEnum};
use rtr_core::{Clock, EpochSec, SystemClock};
use rtr_serve::{
    AppState, AuditBus, FileRtSource, ReloadSource, RtFrameSource, ServeConfig,
    load_platform_layouts_for_state, load_static_config_hashes, reload_timetable,
    run_refresh_loop_with_observer, spawn_servers,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Role {
    Monolith,
    Control,
    Edge,
}

impl Role {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Monolith => "monolith",
            Self::Control => "control",
            Self::Edge => "edge",
        }
    }

    /// Roles that need the control-plane crates (`rtr-ml`, `rtr-archive`).
    const fn needs_control_features(self) -> bool {
        matches!(self, Self::Monolith | Self::Control)
    }
}

const fn default_role() -> &'static str {
    if cfg!(feature = "control") {
        "monolith"
    } else {
        "edge"
    }
}

/// Resilient Transit Router v2 server.
#[derive(Debug, Parser)]
#[command(name = "rtr", version, about)]
struct Args {
    /// Deployment role. Defaults to `monolith` (or `edge` in an edge-only build).
    #[arg(long, value_enum, default_value = default_role())]
    role: Role,

    /// Public HTTP bind address.
    #[arg(long, env = "RTR_BIND", default_value = "127.0.0.1:8080")]
    bind: SocketAddr,

    /// Admin HTTP bind address (loopback strongly recommended).
    #[arg(long, env = "ADMIN_BIND", default_value = "127.0.0.1:8081")]
    admin_bind: SocketAddr,

    /// Directory containing `fv_free.zip` + `rv_free.zip` (or `fv_free/` + `rv_free/`).
    #[arg(long, env = "RTR_GTFS_DIR")]
    gtfs_dir: Option<PathBuf>,

    /// Local GTFS-RT `.pb` file to poll (side-by-side verification; no network).
    #[arg(long, env = "RTR_RT_FILE")]
    rt_file: Option<PathBuf>,

    /// Conditional-GET HTTP/HTTPS GTFS-RT protobuf feed URL (`control`/`monolith` only).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RT_URL")]
    rt_url: Option<String>,

    /// Persistent `ETag` / `If-Modified-Since` state file for `--rt-url` (`control`/`monolith` only).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RT_ETAG_FILE")]
    rt_etag_file: Option<PathBuf>,

    /// Optional fallback GTFS-RT URL(s) tried when `--rt-url` fails after retries.
    #[cfg(feature = "control")]
    #[arg(
        long = "rt-fallback-url",
        env = "RTR_RT_FALLBACK_URL",
        value_delimiter = ','
    )]
    rt_fallback_urls: Vec<String>,

    /// Optional PEM-encoded mTLS client certificate path for `--rt-url` (`control`/`monolith` only).
    /// Falls back to `MOBILITHEK_CERT_PATH` only when `--rt-url` targets `mobilithek.info`
    /// (or a subdomain) and neither explicit flag is given.
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RT_CLIENT_CERT")]
    rt_client_cert: Option<PathBuf>,

    /// Optional PEM-encoded mTLS client private key path for `--rt-url` (`control`/`monolith` only).
    /// Falls back to `MOBILITHEK_KEY_PATH` only when `--rt-url` targets `mobilithek.info`
    /// (or a subdomain) and neither explicit flag is given.
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RT_CLIENT_KEY")]
    rt_client_key: Option<PathBuf>,

    /// Restrict static GTFS ingestion to DB-rail agencies only (default: all German rail FV+RV).
    #[arg(long, env = "RTR_DB_RAIL_ONLY", default_value_t = false)]
    db_rail_only: bool,

    /// Restrict static GTFS ingestion to rail route types (`2` and `100..=117`).
    #[arg(long, env = "RTR_RAIL_ONLY", default_value_t = false)]
    rail_only: bool,

    /// Allow ingesting a single unified GTFS feed zip (e.g. `delfi_static.zip`) when
    /// `fv_free.zip` and `rv_free.zip` are absent.
    #[arg(long, env = "RTR_SINGLE_GTFS_FEED", default_value_t = false)]
    single_gtfs_feed: bool,

    /// Inclusive future service days loaded when `--service-date` is unset (`2` = today..today+2).
    #[arg(long, env = "RTR_SERVICE_DAYS_AHEAD", default_value_t = 2)]
    service_days_ahead: u32,

    /// Optional full-span static GTFS zip or directory (e.g. `data/raw_delfi/delfi_static.zip`)
    /// powering lazy on-demand future-date routing across the entire calendar span.
    #[arg(long, env = "RTR_FUTURE_GTFS_PATH")]
    future_gtfs_path: Option<PathBuf>,

    /// Max materialized future-horizon days retained in LRU memory.
    #[arg(long, env = "RTR_HORIZON_CACHE_DAYS", default_value_t = rtr_serve::DEFAULT_HORIZON_CACHE_DAYS)]
    horizon_cache_days: usize,

    /// Disable automatic compact `TemplateHorizon` loading from `--gtfs-dir`.
    #[arg(long, env = "RTR_NO_TEMPLATE_HORIZON", default_value_t = false)]
    no_template_horizon: bool,

    /// Optional path to curated `transfer_times.json` (defaults to `<data-dir>/transfer_times.json`).
    #[arg(long, env = "RTR_TRANSFER_TIMES")]
    transfer_times: Option<PathBuf>,

    /// Optional path to 1D `platform_layouts.json` (defaults to `<data-dir>/platform_layouts.json`).
    #[arg(long, env = "RTR_PLATFORM_LAYOUTS")]
    platform_layouts: Option<PathBuf>,

    /// Directory holding static JSON configs (`transfer_times`,
    /// `systemanschluss_holds`, `hub_platforms`, `calendar_ferien_de`); hashed
    /// into every `ReplayManifest`.
    #[arg(long, env = "RTR_DATA_DIR")]
    data_dir: Option<PathBuf>,

    /// Built SPA directory (served only if it contains `index.html`).
    #[arg(long, env = "RTR_WEB_DIST", default_value = "web-app/dist")]
    web_dist: PathBuf,

    /// Append audit events as JSONL to this file.
    #[arg(long, env = "RTR_AUDIT_JSONL")]
    audit_jsonl: Option<PathBuf>,

    /// GTFS-RT poll interval in seconds.
    #[arg(long, env = "RTR_RT_POLL_SECS", default_value_t = 15)]
    rt_poll_secs: u64,

    /// Serve (flagged degraded) even when no forecast model is loaded.
    /// Never fabricates quantiles; a *stale* forecast still fails `/readyz`.
    #[arg(long)]
    allow_no_forecast: bool,

    /// Explicit service date(s) `YYYY-MM-DD` (default: today in Europe/Berlin).
    #[arg(long = "service-date", value_name = "YYYY-MM-DD")]
    service_dates: Vec<String>,

    /// Routing pool threads (`0` = auto).
    #[arg(long, default_value_t = 0)]
    routing_threads: usize,

    /// Max concurrent `/api/route` computations before `503`.
    #[arg(long, default_value_t = 16)]
    max_concurrent_routes: usize,

    /// Champion `.rtrm` v2 model bundle path (`control`/`monolith` only).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RTRM_BUNDLE")]
    rtrm_bundle: Option<PathBuf>,

    /// Champion `.rtrm` v2 Ed25519 verifying key path (`control`/`monolith` only).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RTRM_PUBKEY")]
    rtrm_pubkey: Option<PathBuf>,

    /// Optional challenger `.rtrm` v2 bundle path for shadow A/B evaluation.
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RTRM_CHALLENGER_BUNDLE")]
    rtrm_challenger_bundle: Option<PathBuf>,

    /// Optional challenger `.rtrm` v2 Ed25519 verifying key path.
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RTRM_CHALLENGER_PUBKEY")]
    rtrm_challenger_pubkey: Option<PathBuf>,

    /// Directory for the hourly CRC32C causal calibration WAL.
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_WAL_DIR")]
    wal_dir: Option<PathBuf>,

    /// Hourly WAL retention window in hours (`1..=168`, default `48`).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_WAL_RETENTION_HOURS", default_value_t = 48)]
    wal_retention_hours: usize,

    /// ML inference worker thread cap (`0` = auto `(available_parallelism / 2).clamp(2, 4)`).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_ML_THREADS", default_value_t = 0)]
    ml_threads: usize,

    /// Root directory for immutable `zstd` Bronze GTFS-RT archives.
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_ARCHIVE_DIR")]
    archive_dir: Option<PathBuf>,

    /// Max disk budget in MiB per `(license, feed_id)` Bronze archive bucket (`0` = disable size pruning).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_ARCHIVE_MAX_MB", default_value_t = 2048)]
    archive_max_mb: u64,

    /// Retention window in hours for Bronze archives (`0` = disable age pruning).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_ARCHIVE_RETENTION_HOURS", default_value_t = 48)]
    archive_retention_hours: u64,

    /// Minimum seconds between archived Bronze frames per `(license, feed_id)` (`0` = every changed frame).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_ARCHIVE_INTERVAL_SECS", default_value_t = 300)]
    archive_interval_secs: u64,

    /// Live ML inference lookahead horizon in seconds (default `21600` = 6h).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_LIVE_LOOKAHEAD_SECS", default_value_t = 21_600)]
    live_lookahead_secs: i64,

    /// Maximum stops retained per trip in live ML inference batches (default `64`).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_LIVE_MAX_STOPS_PER_TRIP", default_value_t = 64)]
    live_max_stops_per_trip: usize,

    /// Maximum sequential inference batches per live ML snapshot (default `4`).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_LIVE_MAX_BATCHES", default_value_t = 4)]
    live_max_batches: usize,

    /// Far-tier inference horizon in seconds (default `129600` = 36h): next-day trips are
    /// inferred on a slower cadence so their itineraries also get forecasts. `0` disables.
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_LIVE_FAR_LOOKAHEAD_SECS", default_value_t = 129_600)]
    live_far_lookahead_secs: i64,

    /// Minimum seconds between far-tier inference passes (default `900`).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_LIVE_FAR_INTERVAL_SECS", default_value_t = 900)]
    live_far_interval_secs: u64,

    /// Maximum sequential batches per far-tier pass (default `16`).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_LIVE_FAR_MAX_BATCHES", default_value_t = 16)]
    live_far_max_batches: usize,
    /// Path to German holidays/school-break JSON (defaults to `<data-dir>/calendar_ferien_de.json`).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_CALENDAR_JSON")]
    calendar_json: Option<PathBuf>,

    /// Enable online causal delay + cancellation recalibration from `HourlyWal`.
    #[cfg(feature = "control")]
    #[arg(
        long,
        env = "RTR_ENABLE_RECALIBRATOR",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    enable_recalibrator: bool,

    /// Minimum seconds between heavy GNN inference cycles (`0` = run on every RT tick).
    /// RT polling and WAL outcome settlement always run on `--rt-poll-secs`.
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_ML_INTERVAL_SECS", default_value_t = 120)]
    ml_interval_secs: u64,

    /// Enable commercial-gated DB OpenBoards v1 primary RT lane (default OFF).
    /// Requires `DB_OPENBOARDS_API_KEY` and `DB_OPENBOARDS_CLIENT_ID` strictly from env.
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_OPENBOARDS_ENABLED", default_value_t = false)]
    openboards_enabled: bool,

    /// DB OpenBoards v1 base URL.
    #[cfg(feature = "control")]
    #[arg(
        long,
        env = "RTR_OPENBOARDS_BASE_URL",
        default_value = rtr_ingest::DEFAULT_OPENBOARDS_BASE_URL
    )]
    openboards_base_url: String,

    /// Path to `openboards_hubs.json` catalog.
    #[cfg(feature = "control")]
    #[arg(
        long,
        env = "RTR_OPENBOARDS_STATIONS_FILE",
        default_value = "data/openboards_hubs.json"
    )]
    openboards_stations_file: PathBuf,

    /// Max sustained DB OpenBoards request rate in RPM (clamped `5..=55`).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_OPENBOARDS_MAX_RPM", default_value_t = 40)]
    openboards_max_rpm: u32,

    /// DB OpenBoards token-bucket burst size (clamped `1..=10`).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_OPENBOARDS_BURST", default_value_t = 5)]
    openboards_burst: u32,

    /// DB OpenBoards `timeWindow` lookahead in minutes (`1..=240`).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_OPENBOARDS_LOOKAHEAD_MIN", default_value_t = 45)]
    openboards_lookahead_min: u32,

    /// DB OpenBoards Tier-1 hub poll interval in seconds (`DIRECT`, 1 EVA/POST).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_OPENBOARDS_TIER1_POLL_SECS", default_value_t = 105)]
    openboards_tier1_poll_secs: u64,

    /// DB OpenBoards Tier-2 round-robin poll interval in seconds (`NONE` batch).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_OPENBOARDS_TIER2_POLL_SECS", default_value_t = 240)]
    openboards_tier2_poll_secs: u64,

    /// Multi-source RT merge mode: `layered` | `failover` | `primary-only`.
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_OPENBOARDS_MERGE_MODE", default_value = "layered")]
    openboards_merge_mode: String,

    /// Allow commercial-gated OpenBoards features into ML/WAL/scoring (default OFF).
    #[cfg(feature = "control")]
    #[arg(
        long,
        env = "RTR_OPENBOARDS_ALLOW_ML_FEATURES",
        default_value_t = false
    )]
    openboards_allow_ml_features: bool,

    /// Optional `has-a.name` SIRI-ET feed URL (`cc_by_4`).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RT_SIRI_URL")]
    rt_siri_url: Option<String>,

    /// Persistent `ETag` / `If-Modified-Since` state file for `--rt-siri-url`.
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RT_SIRI_ETAG_FILE")]
    rt_siri_etag_file: Option<PathBuf>,

    /// Explicit host-scoped HTTP allowlist entry for `--rt-siri-url` (never global TLS bypass).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RT_SIRI_ALLOW_HTTP_HOST")]
    rt_siri_allow_http_host: Option<String>,

    /// Polling interval in seconds for the optional SIRI-ET lane.
    #[cfg(feature = "control")]
    #[arg(
        long,
        env = "RTR_RT_SIRI_POLL_SECS",
        default_value_t = rtr_serve::config::DEFAULT_RT_SIRI_POLL_SECS
    )]
    rt_siri_poll_secs: u64,
}

fn init_tracing() {
    let level = std::env::var("RTR_LOG")
        .ok()
        .and_then(|s| s.parse::<tracing::Level>().ok())
        .unwrap_or(tracing::Level::INFO);
    tracing_subscriber::fmt().with_max_level(level).init();
}

fn parse_dates(raw: &[String]) -> Result<Vec<NaiveDate>, String> {
    raw.iter()
        .map(|s| {
            NaiveDate::parse_from_str(s.trim(), "%Y-%m-%d")
                .map_err(|e| format!("invalid --service-date {s:?}: {e}"))
        })
        .collect()
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => tracing::info!("received SIGINT; shutting down gracefully"),
        () = terminate => tracing::info!("received SIGTERM; shutting down gracefully"),
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    init_tracing();
    let args = Args::parse();
    match run(args).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("rtr: {msg}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(feature = "control")]
fn non_empty_path(path: Option<PathBuf>) -> Option<PathBuf> {
    path.filter(|p| {
        p.to_str()
            .map_or(!p.as_os_str().is_empty(), |s| !s.trim().is_empty())
    })
}

#[cfg(feature = "control")]
fn is_mobilithek_url(raw_url: &str) -> bool {
    let Some((_scheme, rest)) = raw_url.trim().split_once("://") else {
        return false;
    };
    let authority_end = rest.find(['/', '?', '#', '\\']).unwrap_or(rest.len());
    let Some(authority) = rest.get(..authority_end) else {
        return false;
    };
    let hostport = authority
        .rsplit_once('@')
        .map_or(authority, |(_, after)| after);
    if hostport.starts_with('[') {
        return false;
    }
    let host = hostport
        .split(':')
        .next()
        .unwrap_or(hostport)
        .trim_end_matches('.')
        .to_ascii_lowercase();
    host == "mobilithek.info" || host.ends_with(".mobilithek.info")
}

#[cfg(feature = "control")]
fn resolve_rt_client_identity(
    explicit_cert: Option<PathBuf>,
    explicit_key: Option<PathBuf>,
    fallback_cert: Option<PathBuf>,
    fallback_key: Option<PathBuf>,
    rt_url: Option<&str>,
) -> (Option<PathBuf>, Option<PathBuf>) {
    let explicit_cert = non_empty_path(explicit_cert);
    let explicit_key = non_empty_path(explicit_key);
    let Some(url) = rt_url else {
        return (explicit_cert, explicit_key);
    };
    if explicit_cert.is_none() && explicit_key.is_none() && is_mobilithek_url(url) {
        (non_empty_path(fallback_cert), non_empty_path(fallback_key))
    } else {
        (explicit_cert, explicit_key)
    }
}

#[cfg(feature = "control")]
fn validate_merge_mode(raw: &str) -> Result<rtr_serve::config::RtMergeMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "layered" => Ok(rtr_serve::config::RtMergeMode::Layered),
        "failover" => Ok(rtr_serve::config::RtMergeMode::Failover),
        "primary-only" | "primary_only" => Ok(rtr_serve::config::RtMergeMode::PrimaryOnly),
        other => Err(format!(
            "invalid --openboards-merge-mode {other:?}: expected layered | failover | primary-only"
        )),
    }
}

fn validate_rt_args(
    rt_file: Option<&std::path::Path>,
    rt_url: Option<&str>,
    rt_etag_file: Option<&std::path::Path>,
    rt_client_cert: Option<&std::path::Path>,
    rt_client_key: Option<&std::path::Path>,
) -> Result<(), String> {
    if rt_file.is_some() && rt_url.is_some() {
        return Err(
            "cannot specify both --rt-url and --rt-file; configure only one GTFS-RT source"
                .to_string(),
        );
    }
    if rt_etag_file.is_some() && rt_url.is_none() {
        return Err("--rt-etag-file requires --rt-url".to_string());
    }
    if (rt_client_cert.is_some() || rt_client_key.is_some()) && rt_url.is_none() {
        return Err("--rt-client-cert and --rt-client-key require --rt-url".to_string());
    }
    if rt_client_cert.is_some() != rt_client_key.is_some() {
        return Err("--rt-client-cert and --rt-client-key must be provided together".to_string());
    }
    Ok(())
}

async fn run(args: Args) -> Result<(), String> {
    if args.role.needs_control_features() && !cfg!(feature = "control") {
        return Err(format!(
            "role `{}` requires the `control` feature; this is an edge-only build",
            args.role.as_str()
        ));
    }
    #[cfg(feature = "control")]
    let rt_url = args
        .rt_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    #[cfg(not(feature = "control"))]
    let rt_url: Option<&str> = None;
    #[cfg(feature = "control")]
    let rt_etag_file = args.rt_etag_file.as_deref();
    #[cfg(not(feature = "control"))]
    let rt_etag_file: Option<&std::path::Path> = None;
    #[cfg(feature = "control")]
    let (rt_client_cert, rt_client_key) = resolve_rt_client_identity(
        args.rt_client_cert,
        args.rt_client_key,
        std::env::var_os("MOBILITHEK_CERT_PATH").map(PathBuf::from),
        std::env::var_os("MOBILITHEK_KEY_PATH").map(PathBuf::from),
        rt_url,
    );
    #[cfg(not(feature = "control"))]
    let (rt_client_cert, rt_client_key): (Option<PathBuf>, Option<PathBuf>) = (None, None);
    validate_rt_args(
        args.rt_file.as_deref(),
        rt_url,
        rt_etag_file,
        rt_client_cert.as_deref(),
        rt_client_key.as_deref(),
    )?;

    let service_dates = parse_dates(&args.service_dates)?;

    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    #[cfg(feature = "control")]
    let rt_fallback_urls: Vec<String> = args
        .rt_fallback_urls
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    #[cfg(feature = "control")]
    let rt_fallback_first = rt_fallback_urls.first().cloned();
    #[cfg(not(feature = "control"))]
    let rt_fallback_first: Option<String> = None;
    #[cfg(feature = "control")]
    let forecast_horizon_sec = args
        .live_lookahead_secs
        .max(args.live_far_lookahead_secs)
        .max(60);
    #[cfg(not(feature = "control"))]
    let forecast_horizon_sec = rtr_serve::config::DEFAULT_FORECAST_HORIZON_SEC;

    let transfer_times_path = args.transfer_times.clone().or_else(|| {
        args.data_dir
            .as_ref()
            .map(|d| d.join("transfer_times.json"))
            .filter(|p| p.is_file())
    });
    #[cfg(feature = "control")]
    let calendar_json_for_config = args.calendar_json.clone().or_else(|| {
        args.data_dir
            .as_ref()
            .map(|d| d.join("calendar_ferien_de.json"))
            .filter(|p| p.is_file())
    });
    #[cfg(not(feature = "control"))]
    let calendar_json_for_config: Option<PathBuf> = None;

    #[cfg(feature = "control")]
    let openboards_enabled = args.openboards_enabled;
    #[cfg(not(feature = "control"))]
    let openboards_enabled = false;
    #[cfg(feature = "control")]
    let rt_merge_mode = validate_merge_mode(&args.openboards_merge_mode)?;
    #[cfg(not(feature = "control"))]
    let rt_merge_mode = rtr_serve::config::RtMergeMode::Layered;
    #[cfg(feature = "control")]
    let rt_openboards_allow_ml_features = args.openboards_allow_ml_features;
    #[cfg(not(feature = "control"))]
    let rt_openboards_allow_ml_features = false;
    #[cfg(feature = "control")]
    let rt_siri_url = args
        .rt_siri_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    #[cfg(not(feature = "control"))]
    let rt_siri_url: Option<String> = None;
    #[cfg(feature = "control")]
    let rt_siri_allow_http_host = args
        .rt_siri_allow_http_host
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    #[cfg(not(feature = "control"))]
    let rt_siri_allow_http_host: Option<String> = None;
    #[cfg(feature = "control")]
    let rt_siri_allow_http_host_copy = rt_siri_allow_http_host.clone();
    #[cfg(feature = "control")]
    let rt_siri_poll_secs = args.rt_siri_poll_secs;
    #[cfg(not(feature = "control"))]
    let rt_siri_poll_secs = rtr_serve::config::DEFAULT_RT_SIRI_POLL_SECS;

    #[cfg(feature = "control")]
    let openboards_creds = if openboards_enabled {
        Some(openboards_rt::OpenBoardsCredentials::from_env()?)
    } else {
        None
    };

    let config = ServeConfig {
        role: args.role.as_str().to_string(),
        allow_no_forecast: args.allow_no_forecast,
        require_rt: args.rt_file.is_some() || rt_url.is_some() || openboards_enabled,
        routing_threads: args.routing_threads,
        max_concurrent_routes: args.max_concurrent_routes,
        web_dist: Some(args.web_dist.clone()),
        admin_token: std::env::var("RTR_ADMIN_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
        static_config_hashes: load_static_config_hashes(args.data_dir.as_deref()),
        service_days_ahead: args.service_days_ahead,
        db_rail_only: args.db_rail_only,
        rail_only: args.rail_only,
        single_gtfs_feed: args.single_gtfs_feed,
        transfer_times_path,
        platform_layouts_path: args.platform_layouts.clone(),
        data_dir: args.data_dir.clone(),
        calendar_json_path: calendar_json_for_config.clone(),
        rt_fallback_url: rt_fallback_first,
        forecast_horizon_sec,
        rt_openboards_enabled: openboards_enabled,
        rt_merge_mode: rt_merge_mode.as_str().to_string(),
        rt_openboards_allow_ml_features,
        rt_siri_url: rt_siri_url.clone(),
        rt_siri_allow_http_host,
        rt_siri_poll_secs,
        future_gtfs_path: args.future_gtfs_path.clone(),
        horizon_cache_days: args.horizon_cache_days,
        enable_template_horizon: !args.no_template_horizon,
        ..ServeConfig::default()
    };
    #[cfg(feature = "control")]
    let stations_csv_file = args
        .gtfs_dir
        .as_deref()
        .map(|d| d.join("stations.csv"))
        .filter(|p| p.is_file())
        .or_else(|| {
            args.data_dir
                .as_deref()
                .map(|d| d.join("raw").join("stations.csv"))
                .filter(|p| p.is_file())
        });
    #[cfg(feature = "control")]
    let openboards_rt_source = match openboards_creds {
        Some(creds) => Some(Arc::new(openboards_rt::OpenBoardsRtSource::new(
            openboards_rt::OpenBoardsRtConfig {
                base_url: args.openboards_base_url.clone(),
                stations_file: args.openboards_stations_file.clone(),
                stations_csv_file: stations_csv_file.clone(),
                feed_id: config.rt_openboards_feed_id.clone(),
                max_rpm: args.openboards_max_rpm,
                burst: args.openboards_burst,
                lookahead_min: args.openboards_lookahead_min,
                tier1_poll: Duration::from_secs(args.openboards_tier1_poll_secs.max(1)),
                tier2_poll: Duration::from_secs(args.openboards_tier2_poll_secs.max(1)),
                tier2_batch_size: openboards_rt::DEFAULT_TIER2_BATCH_SIZE,
                allow_http_loopback: false,
            },
            creds,
        )?)),
        None => None,
    };
    #[cfg(feature = "control")]
    let mtls_enabled = rt_client_cert.is_some();
    #[cfg(feature = "control")]
    let http_rt_source = match rt_url {
        Some(url) => Some(Arc::new(http_rt::HttpRtSource::new_with_options(
            config.rt_feed_id.clone(),
            url,
            rt_fallback_urls,
            args.rt_etag_file.clone(),
            rt_client_cert,
            rt_client_key,
        )?)),
        None => None,
    };
    #[cfg(feature = "control")]
    let rt_siri_etag_file = args.rt_siri_etag_file.clone();
    #[cfg(feature = "control")]
    if rt_siri_etag_file.is_some() && rt_siri_url.is_none() {
        return Err("--rt-siri-etag-file requires --rt-siri-url".to_string());
    }
    #[cfg(feature = "control")]
    let siri_rt_source = match rt_siri_url.as_deref() {
        Some(url) => {
            let mut siri_cfg =
                siri_rt::SiriRtConfig::new(url, Duration::from_secs(rt_siri_poll_secs.max(1)));
            siri_cfg.stations_file = Some(args.openboards_stations_file.clone());
            siri_cfg.stations_csv_file = stations_csv_file;
            siri_cfg.etag_file = rt_siri_etag_file;
            if let Some(host) = rt_siri_allow_http_host_copy {
                siri_cfg.allow_insecure_http_hosts.push(host);
            }
            Some(Arc::new(siri_rt::SiriRtSource::new(siri_cfg)?))
        }
        None => None,
    };
    let (audit, audit_task) = AuditBus::spawn(
        config.audit_capacity,
        Arc::clone(&clock),
        args.audit_jsonl.clone(),
    );
    let reload_source = args.gtfs_dir.clone().map(|gtfs_dir| ReloadSource {
        gtfs_dir,
        service_dates,
    });
    let state = AppState::new(config, clock, audit, reload_source).map_err(|e| e.to_string())?;
    state.world.set_rt_merge_mode(rt_merge_mode);
    state.world.set_rt_openboards_enabled(openboards_enabled);
    state
        .world
        .set_rt_openboards_feed_id(state.config.rt_openboards_feed_id.clone());
    #[cfg(feature = "control")]
    state.world.set_rt_siri_configured(siri_rt_source.is_some());
    #[cfg(not(feature = "control"))]
    state.world.set_rt_siri_configured(false);

    #[cfg(feature = "control")]
    let calendar_json = calendar_json_for_config;
    #[cfg(feature = "control")]
    let control_plane = control::ControlPlane::start(
        Arc::clone(&state),
        control::ControlConfig {
            rtrm_bundle: args.rtrm_bundle.clone(),
            rtrm_pubkey: args.rtrm_pubkey.clone(),
            rtrm_challenger_bundle: args.rtrm_challenger_bundle.clone(),
            rtrm_challenger_pubkey: args.rtrm_challenger_pubkey.clone(),
            wal_dir: args.wal_dir.clone(),
            wal_retention_hours: args.wal_retention_hours,
            archive_dir: args.archive_dir.clone(),
            archive_max_mb: args.archive_max_mb,
            archive_retention_hours: args.archive_retention_hours,
            archive_interval_secs: args.archive_interval_secs,
            ml_threads: args.ml_threads,
            ml_interval_secs: args.ml_interval_secs,
            live_lookahead_secs: args.live_lookahead_secs,
            live_max_stops_per_trip: args.live_max_stops_per_trip,
            live_max_batches: args.live_max_batches,
            live_far_lookahead_secs: args.live_far_lookahead_secs,
            live_far_interval_secs: args.live_far_interval_secs,
            live_far_max_batches: args.live_far_max_batches,
            calendar_json,
            enable_recalibrator: args.enable_recalibrator,
        },
    )?;

    #[cfg(feature = "control")]
    let rt_observer = control_plane.rt_observer();
    #[cfg(feature = "control")]
    let bronze_sink: Option<Arc<dyn control::OpenFrameSink>> = control_plane
        .bronze_observer()
        .map(|b| b as Arc<dyn control::OpenFrameSink>);
    #[cfg(not(feature = "control"))]
    let rt_observer: Option<Arc<dyn rtr_serve::RtFrameObserver>> = None;

    if state.reload_source.is_some() {
        match reload_timetable(&state).await {
            Ok(report) => tracing::info!(
                stops = report.stops,
                trips = report.trips,
                elapsed_ms = report.elapsed_ms,
                "static timetable loaded"
            ),
            // Stay up: /livez = 200, /readyz = 503 missing_feed (honest).
            Err(err) => tracing::error!(%err, "initial timetable load failed; serving unready"),
        }
    } else {
        if let Err(err) = load_platform_layouts_for_state(&state, None) {
            tracing::error!(%err, "initial platform_layouts load failed");
        }
        tracing::warn!("no --gtfs-dir: timetable unloaded; /readyz will report missing_feed");
    }

    let poll_interval = Duration::from_secs(args.rt_poll_secs.max(1));
    #[cfg(feature = "control")]
    let siri_bronze_sink = bronze_sink.clone();
    #[cfg(feature = "control")]
    let refresh_task = if let Some(http_src) = http_rt_source {
        tracing::info!(
            url = %http_src.redacted_url(),
            etag_file = ?args.rt_etag_file,
            mtls_enabled,
            poll_secs = poll_interval.as_secs(),
            "starting conditional-GET HTTP GTFS-RT poller"
        );
        Some(tokio::spawn(http_rt::run_http_refresh_loop(
            Arc::clone(&state),
            http_src,
            poll_interval,
            bronze_sink,
        )))
    } else {
        args.rt_file.clone().map(|rt_file| {
            let source: Arc<dyn RtFrameSource> = Arc::new(FileRtSource::new(rt_file));
            tokio::spawn(run_refresh_loop_with_observer(
                Arc::clone(&state),
                source,
                poll_interval,
                rt_observer,
            ))
        })
    };
    #[cfg(feature = "control")]
    let openboards_task = openboards_rt_source.map(|ob_src| {
        let (t1, t2) = ob_src.hub_counts();
        tracing::info!(
            feed_id = %ob_src.feed_id(),
            base_url = %ob_src.redacted_base_url(),
            tier1_hubs = t1,
            tier2_hubs = t2,
            merge_mode = rt_merge_mode.as_str(),
            allow_ml_features = rt_openboards_allow_ml_features,
            tier1_poll_secs = ob_src.tier1_poll().as_secs(),
            "starting commercial-gated DB OpenBoards RT poller (non-archived)"
        );
        tokio::spawn(openboards_rt::run_openboards_refresh_loop(
            Arc::clone(&state),
            ob_src,
        ))
    });
    #[cfg(feature = "control")]
    let siri_task = siri_rt_source.map(|siri_src| {
        tracing::info!(
            feed_id = %siri_src.feed_id(),
            url = %siri_src.redacted_url(),
            poll_secs = siri_src.poll_interval().as_secs(),
            "starting open-licensed SIRI-ET XML poller (CC BY 4.0)"
        );
        tokio::spawn(siri_rt::run_siri_refresh_loop(
            Arc::clone(&state),
            siri_src,
            siri_bronze_sink,
        ))
    });
    #[cfg(not(feature = "control"))]
    let refresh_task = args.rt_file.clone().map(|rt_file| {
        let source: Arc<dyn RtFrameSource> = Arc::new(FileRtSource::new(rt_file));
        tokio::spawn(run_refresh_loop_with_observer(
            Arc::clone(&state),
            source,
            poll_interval,
            rt_observer,
        ))
    });

    let rollover_task = if state
        .reload_source
        .as_ref()
        .is_some_and(|src| src.service_dates.is_empty())
    {
        let st = Arc::clone(&state);
        Some(tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(60));
            ticker.tick().await;
            let mut last_success_berlin =
                rtr_serve::berlin_date(st.now()).map(|d| d.format("%Y-%m-%d").to_string());
            let mut next_retry_at: Option<EpochSec> = None;
            let mut consecutive_failures: u32 = 0;
            loop {
                ticker.tick().await;
                let now = st.now();
                let Some(today) = rtr_serve::berlin_date(now) else {
                    continue;
                };
                let today_str = today.format("%Y-%m-%d").to_string();
                if last_success_berlin.as_deref() == Some(today_str.as_str()) {
                    continue;
                }
                if next_retry_at.is_some_and(|t| now.get() < t.get()) {
                    continue;
                }
                let loaded = st.world.loaded_service_dates();
                if rtr_serve::needs_midnight_rollover_with_horizon(
                    &loaded,
                    &today_str,
                    st.config.service_days_ahead,
                ) {
                    tracing::info!(
                        today = %today_str,
                        prev_first = ?loaded.first(),
                        "Europe/Berlin midnight rollover detected; reloading timetable"
                    );
                    match reload_timetable(&st).await {
                        Ok(_) => {
                            last_success_berlin = Some(today_str);
                            consecutive_failures = 0;
                            next_retry_at = None;
                        }
                        Err(err) => {
                            consecutive_failures = consecutive_failures.saturating_add(1);
                            let shift = consecutive_failures.saturating_sub(1).min(6);
                            let backoff_secs = (60_i64.saturating_mul(1_i64 << shift)).min(3600);
                            next_retry_at =
                                Some(EpochSec::new(now.get().saturating_add(backoff_secs)));
                            tracing::error!(
                                %err,
                                consecutive_failures,
                                backoff_secs,
                                "midnight rollover timetable reload failed"
                            );
                        }
                    }
                } else if !loaded.is_empty() {
                    last_success_berlin = Some(today_str);
                    consecutive_failures = 0;
                    next_retry_at = None;
                }
            }
        }))
    } else {
        None
    };

    let handle = spawn_servers(Arc::clone(&state), args.bind, Some(args.admin_bind))
        .await
        .map_err(|e| format!("failed to bind listeners: {e}"))?;
    tracing::info!(
        public = %handle.public_addr,
        admin = ?handle.admin_addr,
        role = args.role.as_str(),
        "rtr listening"
    );
    handle.shutdown_on(shutdown_signal());
    handle.wait().await;
    if let Some(task) = rollover_task {
        task.abort();
        let _ = task.await;
    }
    if let Some(task) = refresh_task {
        task.abort();
        let _ = task.await;
    }
    #[cfg(feature = "control")]
    if let Some(task) = openboards_task {
        task.abort();
        let _ = task.await;
    }
    #[cfg(feature = "control")]
    if let Some(task) = siri_task {
        task.abort();
        let _ = task.await;
    }
    #[cfg(feature = "control")]
    control_plane.shutdown();
    drop(state);
    let _ = tokio::time::timeout(Duration::from_secs(5), audit_task).await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn rt_arg_validation_rejects_conflicts_and_orphan_etag_file() {
        assert!(validate_rt_args(None, None, None, None, None).is_ok());
        assert!(validate_rt_args(Some(Path::new("a.pb")), None, None, None, None).is_ok());
        assert!(
            validate_rt_args(None, Some("https://example.com/rt.pb"), None, None, None).is_ok()
        );
        assert!(
            validate_rt_args(
                None,
                Some("https://example.com/rt.pb"),
                Some(Path::new("etag.json")),
                None,
                None,
            )
            .is_ok()
        );
        assert!(
            validate_rt_args(
                None,
                Some("https://example.com/rt.pb"),
                Some(Path::new("etag.json")),
                Some(Path::new("client.crt")),
                Some(Path::new("client.key")),
            )
            .is_ok()
        );
        let conflict = validate_rt_args(
            Some(Path::new("a.pb")),
            Some("https://example.com/rt.pb"),
            None,
            None,
            None,
        );
        assert!(conflict.is_err());
        let orphan = validate_rt_args(None, None, Some(Path::new("etag.json")), None, None);
        assert!(orphan.is_err());
        assert!(validate_rt_args(None, None, None, Some(Path::new("c.crt")), None).is_err());
        assert!(validate_rt_args(None, None, None, None, Some(Path::new("c.key"))).is_err());
        assert!(
            validate_rt_args(
                None,
                None,
                None,
                Some(Path::new("c.crt")),
                Some(Path::new("c.key")),
            )
            .is_err()
        );
        assert!(
            validate_rt_args(
                None,
                Some("https://example.com/rt.pb"),
                None,
                Some(Path::new("c.crt")),
                None,
            )
            .is_err()
        );
        assert!(
            validate_rt_args(
                None,
                Some("https://example.com/rt.pb"),
                None,
                None,
                Some(Path::new("c.key")),
            )
            .is_err()
        );
    }

    #[cfg(feature = "control")]
    #[test]
    fn mtls_identity_resolution_handles_fallbacks_and_empty_paths() {
        let fb_cert = Some(PathBuf::from("fb.crt"));
        let fb_key = Some(PathBuf::from("fb.key"));
        let mobilithek = Some("https://api.mobilithek.info/feed.pb");
        let non_mobilithek = Some("https://realtime.gtfs.de/realtime-free.pb");

        // Fallback env vars are ignored when --rt-url is unset.
        assert_eq!(
            resolve_rt_client_identity(None, None, fb_cert.clone(), fb_key.clone(), None),
            (None, None)
        );

        // Fallback env vars apply on mobilithek.info and subdomains (case-insensitive).
        assert_eq!(
            resolve_rt_client_identity(None, None, fb_cert.clone(), fb_key.clone(), mobilithek),
            (fb_cert.clone(), fb_key.clone())
        );
        assert_eq!(
            resolve_rt_client_identity(
                None,
                None,
                fb_cert.clone(),
                fb_key.clone(),
                Some("https://MOBILITHEK.INFO:443/feed.pb")
            ),
            (fb_cert.clone(), fb_key.clone())
        );

        // Fallback env vars must NOT apply to non-Mobilithek hosts or lookalikes.
        for other in [
            non_mobilithek,
            Some("https://evil-mobilithek.info/feed.pb"),
            Some("https://mobilithek.info.evil.example/feed.pb"),
            Some("https://user@mobilithek.info@evil.example/feed.pb"),
            Some("https://evil.example?https://mobilithek.info"),
        ] {
            assert_eq!(
                resolve_rt_client_identity(None, None, fb_cert.clone(), fb_key.clone(), other),
                (None, None),
                "unexpected fallback for {other:?}"
            );
        }

        // Explicit flags always apply regardless of host.
        let ex_cert = Some(PathBuf::from("ex.crt"));
        let ex_key = Some(PathBuf::from("ex.key"));
        assert_eq!(
            resolve_rt_client_identity(
                ex_cert.clone(),
                ex_key.clone(),
                fb_cert.clone(),
                fb_key.clone(),
                non_mobilithek
            ),
            (ex_cert, ex_key)
        );

        // Empty/whitespace env strings normalize to None.
        assert_eq!(
            resolve_rt_client_identity(
                Some(PathBuf::from("")),
                Some(PathBuf::from("   ")),
                Some(PathBuf::from("")),
                Some(PathBuf::from(" ")),
                mobilithek
            ),
            (None, None)
        );

        // Partial explicit flag must NOT silently mix with fallback env vars.
        assert_eq!(
            resolve_rt_client_identity(
                Some(PathBuf::from("ex.crt")),
                None,
                fb_cert,
                fb_key,
                mobilithek
            ),
            (Some(PathBuf::from("ex.crt")), None)
        );
    }

    #[cfg(feature = "control")]
    #[test]
    fn merge_mode_validation_accepts_known_and_rejects_typos() {
        use rtr_serve::config::RtMergeMode;
        assert_eq!(validate_merge_mode("layered"), Ok(RtMergeMode::Layered));
        assert_eq!(validate_merge_mode("failover"), Ok(RtMergeMode::Failover));
        assert_eq!(
            validate_merge_mode("primary-only"),
            Ok(RtMergeMode::PrimaryOnly)
        );
        assert_eq!(
            validate_merge_mode("PRIMARY_ONLY"),
            Ok(RtMergeMode::PrimaryOnly)
        );
        assert!(validate_merge_mode("invalid").is_err());
    }
}
