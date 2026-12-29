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
    #[arg(long, env = "RTR_ROLE", value_enum, default_value = default_role())]
    role: Role,

    /// Public HTTP bind address.
    #[arg(long, env = "RTR_BIND", default_value = "127.0.0.1:8080")]
    bind: SocketAddr,

    /// Admin HTTP bind address (loopback strongly recommended).
    #[arg(long, env = "ADMIN_BIND", default_value = "127.0.0.1:8081")]
    admin_bind: SocketAddr,

    /// Directory containing `fv_free.zip` + `rv_free.zip` (or `fv_free/` + `rv_free/`).
    #[arg(long, env = "RTR_GTFS_DIR", value_parser = parse_path_allow_empty())]
    gtfs_dir: Option<PathBuf>,

    /// Local GTFS-RT `.pb` file to poll (side-by-side verification; no network).
    #[arg(long, env = "RTR_RT_FILE", value_parser = parse_path_allow_empty())]
    rt_file: Option<PathBuf>,

    /// Conditional-GET HTTP/HTTPS GTFS-RT protobuf feed URL (`control`/`monolith` only).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RT_URL")]
    rt_url: Option<String>,

    /// Persistent `ETag` / `If-Modified-Since` state file for `--rt-url` (`control`/`monolith` only).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RT_ETAG_FILE", value_parser = parse_path_allow_empty())]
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
    #[arg(long, env = "RTR_RT_CLIENT_CERT", value_parser = parse_path_allow_empty())]
    rt_client_cert: Option<PathBuf>,

    /// Optional PEM-encoded mTLS client private key path for `--rt-url` (`control`/`monolith` only).
    /// Falls back to `MOBILITHEK_KEY_PATH` only when `--rt-url` targets `mobilithek.info`
    /// (or a subdomain) and neither explicit flag is given.
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RT_CLIENT_KEY", value_parser = parse_path_allow_empty())]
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
    #[arg(long, env = "RTR_FUTURE_GTFS_PATH", value_parser = parse_path_allow_empty())]
    future_gtfs_path: Option<PathBuf>,

    /// Max materialized future-horizon days retained in LRU memory.
    #[arg(long, env = "RTR_HORIZON_CACHE_DAYS", default_value_t = rtr_serve::DEFAULT_HORIZON_CACHE_DAYS)]
    horizon_cache_days: usize,

    /// Disable automatic compact `TemplateHorizon` loading from `--gtfs-dir`.
    #[arg(long, env = "RTR_NO_TEMPLATE_HORIZON", default_value_t = false)]
    no_template_horizon: bool,

    /// Optional path to curated `transfer_times.json` (defaults to `<data-dir>/transfer_times.json`).
    #[arg(long, env = "RTR_TRANSFER_TIMES", value_parser = parse_path_allow_empty())]
    transfer_times: Option<PathBuf>,

    /// Optional path to 1D `platform_layouts.json` (defaults to `<data-dir>/platform_layouts.json`).
    #[arg(long, env = "RTR_PLATFORM_LAYOUTS", value_parser = parse_path_allow_empty())]
    platform_layouts: Option<PathBuf>,

    /// Directory holding static JSON configs (`transfer_times`,
    /// `systemanschluss_holds`, `hub_platforms`, `calendar_ferien_de`); hashed
    /// into every `ReplayManifest`.
    #[arg(long, env = "RTR_DATA_DIR", value_parser = parse_path_allow_empty())]
    data_dir: Option<PathBuf>,

    /// Built SPA directory (served only if it contains `index.html`).
    #[arg(long, env = "RTR_WEB_DIST", default_value = "web-app/dist", value_parser = parse_path_allow_empty())]
    web_dist: PathBuf,

    /// Disable serving the built SPA even if `--web-dist` contains `index.html`.
    #[arg(long, env = "RTR_NO_SPA", default_value_t = false)]
    no_spa: bool,

    /// Append audit events as JSONL to this file.
    #[arg(long, env = "RTR_AUDIT_JSONL", value_parser = parse_path_allow_empty())]
    audit_jsonl: Option<PathBuf>,

    /// GTFS-RT poll interval in seconds.
    #[arg(long, env = "RTR_RT_POLL_SECS", default_value_t = 15)]
    rt_poll_secs: u64,

    /// Seconds after which an unchanged RT payload hash is considered frozen.
    #[arg(
        long,
        env = "RTR_RT_FREEZE_THRESHOLD_SEC",
        default_value_t = rtr_ingest::DEFAULT_RT_FREEZE_THRESHOLD_SEC
    )]
    rt_freeze_threshold_sec: i64,

    /// Serve (flagged degraded) even when no forecast model is loaded.
    /// Never fabricates quantiles; a *stale* forecast still fails `/readyz`.
    #[arg(long, env = "RTR_ALLOW_NO_FORECAST", default_value_t = false)]
    allow_no_forecast: bool,

    /// Explicit service date(s) `YYYY-MM-DD` (default: today in Europe/Berlin).
    #[arg(
        long = "service-date",
        env = "RTR_SERVICE_DATE",
        value_delimiter = ',',
        value_name = "YYYY-MM-DD"
    )]
    service_dates: Vec<String>,

    /// Routing pool threads (`0` = auto).
    #[arg(long, env = "RTR_ROUTING_THREADS", default_value_t = 0)]
    routing_threads: usize,

    /// Max concurrent `/api/route` computations before `503`.
    #[arg(long, env = "RTR_MAX_CONCURRENT_ROUTES", default_value_t = 16)]
    max_concurrent_routes: usize,

    /// Max concurrent `/api/events` SSE streams before `503`.
    #[arg(long, env = "RTR_MAX_SSE_CLIENTS", default_value_t = 256)]
    max_sse_clients: usize,

    /// Pre-shutdown drain window in seconds (`>0` flips `/readyz` to `503 draining` before exit).
    #[arg(long, env = "RTR_DRAIN_SECS", default_value_t = 0)]
    drain_secs: u64,

    /// Champion `.rtrm` v2 model bundle path (`control`/`monolith` only).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RTRM_BUNDLE", value_parser = parse_path_allow_empty())]
    rtrm_bundle: Option<PathBuf>,

    /// Champion `.rtrm` v2 Ed25519 verifying key path (`control`/`monolith` only).
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RTRM_PUBKEY", value_parser = parse_path_allow_empty())]
    rtrm_pubkey: Option<PathBuf>,

    /// Optional challenger `.rtrm` v2 bundle path for shadow A/B evaluation.
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RTRM_CHALLENGER_BUNDLE", value_parser = parse_path_allow_empty())]
    rtrm_challenger_bundle: Option<PathBuf>,

    /// Optional challenger `.rtrm` v2 Ed25519 verifying key path.
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_RTRM_CHALLENGER_PUBKEY", value_parser = parse_path_allow_empty())]
    rtrm_challenger_pubkey: Option<PathBuf>,

    /// Directory for the hourly CRC32C causal calibration WAL.
    #[cfg(feature = "control")]
    #[arg(long, env = "RTR_WAL_DIR", value_parser = parse_path_allow_empty())]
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
    #[arg(long, env = "RTR_ARCHIVE_DIR", value_parser = parse_path_allow_empty())]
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
    #[arg(long, env = "RTR_CALENDAR_JSON", value_parser = parse_path_allow_empty())]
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
        default_value = "data/openboards_hubs.json",
        value_parser = parse_path_allow_empty()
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
    #[arg(long, env = "RTR_RT_SIRI_ETAG_FILE", value_parser = parse_path_allow_empty())]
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
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| {
            NaiveDate::parse_from_str(s, "%Y-%m-%d")
                .map_err(|e| format!("invalid --service-date {s:?}: {e}"))
        })
        .collect()
}

struct ShutdownWatcher {
    #[cfg(unix)]
    sigint: Option<tokio::signal::unix::Signal>,
    #[cfg(unix)]
    sigterm: Option<tokio::signal::unix::Signal>,
}

impl ShutdownWatcher {
    fn new() -> Self {
        #[cfg(unix)]
        {
            let sigint =
                match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()) {
                    Ok(sig) => Some(sig),
                    Err(err) => {
                        tracing::warn!(%err, "failed to register SIGINT handler");
                        None
                    }
                };
            let sigterm =
                match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                    Ok(sig) => Some(sig),
                    Err(err) => {
                        tracing::warn!(%err, "failed to register SIGTERM handler");
                        None
                    }
                };
            Self { sigint, sigterm }
        }
        #[cfg(not(unix))]
        {
            Self {}
        }
    }

    async fn wait_next(&mut self) -> &'static str {
        #[cfg(unix)]
        {
            let int_fut = async {
                match self.sigint.as_mut() {
                    Some(sig) => match sig.recv().await {
                        Some(()) => {}
                        None => std::future::pending::<()>().await,
                    },
                    None => {
                        let _ = tokio::signal::ctrl_c().await;
                    }
                }
            };
            let term_fut = async {
                match self.sigterm.as_mut() {
                    Some(sig) => match sig.recv().await {
                        Some(()) => {}
                        None => std::future::pending::<()>().await,
                    },
                    None => std::future::pending::<()>().await,
                }
            };
            tokio::select! {
                () = int_fut => "SIGINT",
                () = term_fut => "SIGTERM",
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
            "SIGINT"
        }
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

/// Allows empty env/CLI path strings (e.g. `RTR_RT_ETAG_FILE=` in `.env` or a
/// systemd drop-in) to pass `clap` parsing so [`non_empty_path`] can normalize
/// them to `None` instead of failing with `a value is required`, while
/// preserving non-UTF-8 Unix paths.
#[derive(Clone, Debug)]
struct AllowEmptyPathParser;

impl clap::builder::TypedValueParser for AllowEmptyPathParser {
    type Value = PathBuf;

    fn parse_ref(
        &self,
        _cmd: &clap::Command,
        _arg: Option<&clap::Arg>,
        value: &std::ffi::OsStr,
    ) -> Result<Self::Value, clap::Error> {
        Ok(PathBuf::from(value))
    }
}

const fn parse_path_allow_empty() -> AllowEmptyPathParser {
    AllowEmptyPathParser
}

fn non_empty_path(path: Option<PathBuf>) -> Option<PathBuf> {
    path.filter(|p| {
        p.to_str()
            .map_or(!p.as_os_str().is_empty(), |s| !s.trim().is_empty())
    })
}

fn non_empty_str(s: Option<String>) -> Option<String> {
    s.map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

fn normalize_web_dist(no_spa: bool, web_dist: PathBuf) -> Option<PathBuf> {
    if no_spa {
        None
    } else {
        non_empty_path(Some(web_dist))
    }
}

const fn compute_require_rt(
    has_rt_file: bool,
    has_rt_url: bool,
    openboards_enabled: bool,
    has_rt_siri_url: bool,
) -> bool {
    has_rt_file || has_rt_url || openboards_enabled || has_rt_siri_url
}

#[cfg(feature = "control")]
struct ResolvedControlArgs {
    rt_url: Option<String>,
    rt_etag_file: Option<PathBuf>,
    rt_fallback_urls: Vec<String>,
    rt_client_cert: Option<PathBuf>,
    rt_client_key: Option<PathBuf>,
    openboards_enabled: bool,
    rt_merge_mode: rtr_serve::config::RtMergeMode,
    rt_openboards_allow_ml_features: bool,
    rt_siri_url: Option<String>,
    rt_siri_etag_file: Option<PathBuf>,
    rt_siri_allow_http_host: Option<String>,
    rt_siri_poll_secs: u64,
    calendar_json: Option<PathBuf>,
    rtrm_bundle: Option<PathBuf>,
    rtrm_pubkey: Option<PathBuf>,
    rtrm_challenger_bundle: Option<PathBuf>,
    rtrm_challenger_pubkey: Option<PathBuf>,
    wal_dir: Option<PathBuf>,
    archive_dir: Option<PathBuf>,
    forecast_horizon_sec: i64,
    ignored_vars: Vec<&'static str>,
}

#[cfg(feature = "control")]
fn resolve_control_args(
    args: &Args,
    data_dir: Option<&std::path::Path>,
    run_control: bool,
    mobilithek_cert_env: Option<PathBuf>,
    mobilithek_key_env: Option<PathBuf>,
) -> Result<ResolvedControlArgs, String> {
    if !run_control {
        let mut ignored = Vec::new();
        if non_empty_str(args.rt_url.clone()).is_some() {
            ignored.push("RTR_RT_URL/--rt-url");
        }
        if non_empty_path(args.rt_etag_file.clone()).is_some() {
            ignored.push("RTR_RT_ETAG_FILE/--rt-etag-file");
        }
        if args.rt_fallback_urls.iter().any(|s| !s.trim().is_empty()) {
            ignored.push("RTR_RT_FALLBACK_URL/--rt-fallback-url");
        }
        if non_empty_path(args.rt_client_cert.clone()).is_some() {
            ignored.push("RTR_RT_CLIENT_CERT/--rt-client-cert");
        }
        if non_empty_path(args.rt_client_key.clone()).is_some() {
            ignored.push("RTR_RT_CLIENT_KEY/--rt-client-key");
        }
        if args.openboards_enabled {
            ignored.push("RTR_OPENBOARDS_ENABLED/--openboards-enabled");
        }
        if non_empty_str(args.rt_siri_url.clone()).is_some() {
            ignored.push("RTR_RT_SIRI_URL/--rt-siri-url");
        }
        if non_empty_path(args.rt_siri_etag_file.clone()).is_some() {
            ignored.push("RTR_RT_SIRI_ETAG_FILE/--rt-siri-etag-file");
        }
        if non_empty_str(args.rt_siri_allow_http_host.clone()).is_some() {
            ignored.push("RTR_RT_SIRI_ALLOW_HTTP_HOST/--rt-siri-allow-http-host");
        }
        if non_empty_path(args.calendar_json.clone()).is_some() {
            ignored.push("RTR_CALENDAR_JSON/--calendar-json");
        }
        if non_empty_path(args.rtrm_bundle.clone()).is_some() {
            ignored.push("RTR_RTRM_BUNDLE/--rtrm-bundle");
        }
        if non_empty_path(args.rtrm_pubkey.clone()).is_some() {
            ignored.push("RTR_RTRM_PUBKEY/--rtrm-pubkey");
        }
        if non_empty_path(args.rtrm_challenger_bundle.clone()).is_some() {
            ignored.push("RTR_RTRM_CHALLENGER_BUNDLE/--rtrm-challenger-bundle");
        }
        if non_empty_path(args.rtrm_challenger_pubkey.clone()).is_some() {
            ignored.push("RTR_RTRM_CHALLENGER_PUBKEY/--rtrm-challenger-pubkey");
        }
        if non_empty_path(args.wal_dir.clone()).is_some() {
            ignored.push("RTR_WAL_DIR/--wal-dir");
        }
        if non_empty_path(args.archive_dir.clone()).is_some() {
            ignored.push("RTR_ARCHIVE_DIR/--archive-dir");
        }
        return Ok(ResolvedControlArgs {
            rt_url: None,
            rt_etag_file: None,
            rt_fallback_urls: Vec::new(),
            rt_client_cert: None,
            rt_client_key: None,
            openboards_enabled: false,
            rt_merge_mode: rtr_serve::config::RtMergeMode::Layered,
            rt_openboards_allow_ml_features: false,
            rt_siri_url: None,
            rt_siri_etag_file: None,
            rt_siri_allow_http_host: None,
            rt_siri_poll_secs: rtr_serve::config::DEFAULT_RT_SIRI_POLL_SECS,
            calendar_json: None,
            rtrm_bundle: None,
            rtrm_pubkey: None,
            rtrm_challenger_bundle: None,
            rtrm_challenger_pubkey: None,
            wal_dir: None,
            archive_dir: None,
            forecast_horizon_sec: rtr_serve::config::DEFAULT_FORECAST_HORIZON_SEC,
            ignored_vars: ignored,
        });
    }

    let rt_url = non_empty_str(args.rt_url.clone());
    let rt_etag_file = non_empty_path(args.rt_etag_file.clone());
    let rt_fallback_urls = args
        .rt_fallback_urls
        .iter()
        .filter_map(|s| non_empty_str(Some(s.clone())))
        .collect();
    let (rt_client_cert, rt_client_key) = resolve_rt_client_identity(
        args.rt_client_cert.clone(),
        args.rt_client_key.clone(),
        mobilithek_cert_env,
        mobilithek_key_env,
        rt_url.as_deref(),
    );
    let rt_merge_mode = validate_merge_mode(&args.openboards_merge_mode)?;
    let rt_siri_url = non_empty_str(args.rt_siri_url.clone());
    let rt_siri_etag_file = non_empty_path(args.rt_siri_etag_file.clone());
    let rt_siri_allow_http_host = non_empty_str(args.rt_siri_allow_http_host.clone());
    let calendar_json = non_empty_path(args.calendar_json.clone()).or_else(|| {
        data_dir
            .map(|d| d.join("calendar_ferien_de.json"))
            .filter(|p| p.is_file())
    });
    let forecast_horizon_sec = args
        .live_lookahead_secs
        .max(args.live_far_lookahead_secs)
        .max(60);
    Ok(ResolvedControlArgs {
        rt_url,
        rt_etag_file,
        rt_fallback_urls,
        rt_client_cert,
        rt_client_key,
        openboards_enabled: args.openboards_enabled,
        rt_merge_mode,
        rt_openboards_allow_ml_features: args.openboards_allow_ml_features,
        rt_siri_url,
        rt_siri_etag_file,
        rt_siri_allow_http_host,
        rt_siri_poll_secs: args.rt_siri_poll_secs,
        calendar_json,
        rtrm_bundle: non_empty_path(args.rtrm_bundle.clone()),
        rtrm_pubkey: non_empty_path(args.rtrm_pubkey.clone()),
        rtrm_challenger_bundle: non_empty_path(args.rtrm_challenger_bundle.clone()),
        rtrm_challenger_pubkey: non_empty_path(args.rtrm_challenger_pubkey.clone()),
        wal_dir: non_empty_path(args.wal_dir.clone()),
        archive_dir: non_empty_path(args.archive_dir.clone()),
        forecast_horizon_sec,
        ignored_vars: Vec::new(),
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

fn validate_siri_args(
    rt_siri_url: Option<&str>,
    rt_siri_etag_file: Option<&std::path::Path>,
) -> Result<(), String> {
    if rt_siri_etag_file.is_some() && rt_siri_url.is_none() {
        return Err("--rt-siri-etag-file requires --rt-siri-url".to_string());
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
    let gtfs_dir = non_empty_path(args.gtfs_dir.clone());
    let rt_file = non_empty_path(args.rt_file.clone());
    let future_gtfs_path = non_empty_path(args.future_gtfs_path.clone());
    let transfer_times_arg = non_empty_path(args.transfer_times.clone());
    let platform_layouts_path = non_empty_path(args.platform_layouts.clone());
    let data_dir = non_empty_path(args.data_dir.clone());
    let audit_jsonl = non_empty_path(args.audit_jsonl.clone());
    let web_dist = normalize_web_dist(args.no_spa, args.web_dist.clone());

    #[cfg(feature = "control")]
    let run_control = args.role.needs_control_features();
    #[cfg(feature = "control")]
    let ctrl = resolve_control_args(
        &args,
        data_dir.as_deref(),
        run_control,
        std::env::var_os("MOBILITHEK_CERT_PATH").map(PathBuf::from),
        std::env::var_os("MOBILITHEK_KEY_PATH").map(PathBuf::from),
    )?;
    #[cfg(feature = "control")]
    if !run_control {
        tracing::info!(
            "running in edge role; control-plane, ML inference, WAL, archive, and remote RT pollers disabled"
        );
        if !ctrl.ignored_vars.is_empty() {
            tracing::warn!(
                ignored = ?ctrl.ignored_vars,
                "ignoring control-only options because --role is edge"
            );
        }
    }

    #[cfg(feature = "control")]
    let rt_url = ctrl.rt_url.as_deref();
    #[cfg(not(feature = "control"))]
    let rt_url: Option<&str> = None;
    #[cfg(feature = "control")]
    let rt_etag_file = ctrl.rt_etag_file.as_deref();
    #[cfg(not(feature = "control"))]
    let rt_etag_file: Option<&std::path::Path> = None;
    #[cfg(feature = "control")]
    let (rt_client_cert, rt_client_key) = (ctrl.rt_client_cert, ctrl.rt_client_key);
    #[cfg(not(feature = "control"))]
    let (rt_client_cert, rt_client_key): (Option<PathBuf>, Option<PathBuf>) = (None, None);
    validate_rt_args(
        rt_file.as_deref(),
        rt_url,
        rt_etag_file,
        rt_client_cert.as_deref(),
        rt_client_key.as_deref(),
    )?;
    #[cfg(feature = "control")]
    let rt_siri_url_ref = ctrl.rt_siri_url.as_deref();
    #[cfg(not(feature = "control"))]
    let rt_siri_url_ref: Option<&str> = None;
    #[cfg(feature = "control")]
    let rt_siri_etag_file_ref = ctrl.rt_siri_etag_file.as_deref();
    #[cfg(not(feature = "control"))]
    let rt_siri_etag_file_ref: Option<&std::path::Path> = None;
    validate_siri_args(rt_siri_url_ref, rt_siri_etag_file_ref)?;

    let service_dates = parse_dates(&args.service_dates)?;

    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    #[cfg(feature = "control")]
    let rt_fallback_urls = ctrl.rt_fallback_urls;
    #[cfg(feature = "control")]
    let rt_fallback_first = rt_fallback_urls.first().cloned();
    #[cfg(not(feature = "control"))]
    let rt_fallback_first: Option<String> = None;
    #[cfg(feature = "control")]
    let forecast_horizon_sec = ctrl.forecast_horizon_sec;
    #[cfg(not(feature = "control"))]
    let forecast_horizon_sec = rtr_serve::config::DEFAULT_FORECAST_HORIZON_SEC;

    let transfer_times_path = transfer_times_arg.or_else(|| {
        data_dir
            .as_ref()
            .map(|d| d.join("transfer_times.json"))
            .filter(|p| p.is_file())
    });
    #[cfg(feature = "control")]
    let calendar_json_for_config = ctrl.calendar_json;
    #[cfg(not(feature = "control"))]
    let calendar_json_for_config: Option<PathBuf> = None;

    #[cfg(feature = "control")]
    let openboards_enabled = ctrl.openboards_enabled;
    #[cfg(not(feature = "control"))]
    let openboards_enabled = false;
    #[cfg(feature = "control")]
    let rt_merge_mode = ctrl.rt_merge_mode;
    #[cfg(not(feature = "control"))]
    let rt_merge_mode = rtr_serve::config::RtMergeMode::Layered;
    #[cfg(feature = "control")]
    let rt_openboards_allow_ml_features = ctrl.rt_openboards_allow_ml_features;
    #[cfg(not(feature = "control"))]
    let rt_openboards_allow_ml_features = false;
    #[cfg(feature = "control")]
    let rt_siri_url = ctrl.rt_siri_url;
    #[cfg(not(feature = "control"))]
    let rt_siri_url: Option<String> = None;
    #[cfg(feature = "control")]
    let rt_siri_allow_http_host = ctrl.rt_siri_allow_http_host;
    #[cfg(not(feature = "control"))]
    let rt_siri_allow_http_host: Option<String> = None;
    #[cfg(feature = "control")]
    let rt_siri_allow_http_host_copy = rt_siri_allow_http_host.clone();
    #[cfg(feature = "control")]
    let rt_siri_poll_secs = ctrl.rt_siri_poll_secs;
    #[cfg(not(feature = "control"))]
    let rt_siri_poll_secs = rtr_serve::config::DEFAULT_RT_SIRI_POLL_SECS;

    #[cfg(feature = "control")]
    let openboards_creds = if run_control && openboards_enabled {
        Some(openboards_rt::OpenBoardsCredentials::from_env()?)
    } else {
        None
    };

    let config = ServeConfig {
        role: args.role.as_str().to_string(),
        allow_no_forecast: args.allow_no_forecast,
        require_rt: compute_require_rt(
            rt_file.is_some(),
            rt_url.is_some(),
            openboards_enabled,
            rt_siri_url.is_some(),
        ),
        rt_freeze_threshold_sec: args.rt_freeze_threshold_sec,
        routing_threads: args.routing_threads,
        max_concurrent_routes: args.max_concurrent_routes,
        max_sse_clients: args.max_sse_clients,
        web_dist,
        admin_token: non_empty_str(std::env::var("RTR_ADMIN_TOKEN").ok()),
        static_config_hashes: load_static_config_hashes(data_dir.as_deref()),
        service_days_ahead: args.service_days_ahead,
        db_rail_only: args.db_rail_only,
        rail_only: args.rail_only,
        single_gtfs_feed: args.single_gtfs_feed,
        transfer_times_path,
        platform_layouts_path,
        data_dir: data_dir.clone(),
        calendar_json_path: calendar_json_for_config.clone(),
        rt_fallback_url: rt_fallback_first,
        forecast_horizon_sec,
        rt_openboards_enabled: openboards_enabled,
        rt_merge_mode: rt_merge_mode.as_str().to_string(),
        rt_openboards_allow_ml_features,
        rt_siri_url: rt_siri_url.clone(),
        rt_siri_allow_http_host,
        rt_siri_poll_secs,
        future_gtfs_path,
        horizon_cache_days: args.horizon_cache_days,
        enable_template_horizon: !args.no_template_horizon,
        ..ServeConfig::default()
    };
    #[cfg(feature = "control")]
    let stations_csv_file = gtfs_dir
        .as_deref()
        .map(|d| d.join("stations.csv"))
        .filter(|p| p.is_file())
        .or_else(|| {
            data_dir
                .as_deref()
                .map(|d| d.join("raw").join("stations.csv"))
                .filter(|p| p.is_file())
        });
    #[cfg(feature = "control")]
    let openboards_stations_file = non_empty_path(Some(args.openboards_stations_file.clone()))
        .unwrap_or_else(|| PathBuf::from("data/openboards_hubs.json"));
    #[cfg(feature = "control")]
    let openboards_rt_source = match openboards_creds {
        Some(creds) => Some(Arc::new(openboards_rt::OpenBoardsRtSource::new(
            openboards_rt::OpenBoardsRtConfig {
                base_url: args.openboards_base_url.clone(),
                stations_file: openboards_stations_file.clone(),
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
            ctrl.rt_etag_file.clone(),
            rt_client_cert,
            rt_client_key,
        )?)),
        None => None,
    };
    #[cfg(feature = "control")]
    let rt_siri_etag_file = ctrl.rt_siri_etag_file;
    #[cfg(feature = "control")]
    let siri_rt_source = match rt_siri_url.as_deref() {
        Some(url) => {
            let mut siri_cfg =
                siri_rt::SiriRtConfig::new(url, Duration::from_secs(rt_siri_poll_secs.max(1)));
            siri_cfg.stations_file = Some(openboards_stations_file);
            siri_cfg.stations_csv_file = stations_csv_file;
            siri_cfg.etag_file = rt_siri_etag_file;
            if let Some(host) = rt_siri_allow_http_host_copy {
                siri_cfg.allow_insecure_http_hosts.push(host);
            }
            Some(Arc::new(siri_rt::SiriRtSource::new(siri_cfg)?))
        }
        None => None,
    };
    let (audit, audit_task) =
        AuditBus::spawn(config.audit_capacity, Arc::clone(&clock), audit_jsonl);
    let reload_source = gtfs_dir.map(|gtfs_dir| ReloadSource {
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
    let control_plane = if run_control {
        Some(control::ControlPlane::start(
            Arc::clone(&state),
            control::ControlConfig {
                rtrm_bundle: ctrl.rtrm_bundle,
                rtrm_pubkey: ctrl.rtrm_pubkey,
                rtrm_challenger_bundle: ctrl.rtrm_challenger_bundle,
                rtrm_challenger_pubkey: ctrl.rtrm_challenger_pubkey,
                wal_dir: ctrl.wal_dir,
                wal_retention_hours: args.wal_retention_hours,
                archive_dir: ctrl.archive_dir,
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
                calendar_json: calendar_json_for_config,
                enable_recalibrator: args.enable_recalibrator,
            },
        )?)
    } else {
        None
    };

    #[cfg(feature = "control")]
    let rt_observer = control_plane
        .as_ref()
        .and_then(control::ControlPlane::rt_observer);
    #[cfg(feature = "control")]
    let bronze_sink: Option<Arc<dyn control::OpenFrameSink>> = control_plane
        .as_ref()
        .and_then(control::ControlPlane::bronze_observer)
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
            etag_file = ?ctrl.rt_etag_file,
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
        rt_file.clone().map(|rt_file| {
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
    let refresh_task = rt_file.clone().map(|rt_file| {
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
    let mut signals = ShutdownWatcher::new();
    let drain_state = Arc::clone(&state);
    let drain_secs = args.drain_secs;
    handle.shutdown_on(async move {
        let signal = signals.wait_next().await;
        tracing::info!(signal, "received shutdown signal; shutting down gracefully");
        if drain_secs > 0 {
            drain_state.set_draining();
            tracing::info!(
                drain_secs,
                "entering pre-shutdown drain window; /readyz now returns 503"
            );
            tokio::select! {
                () = tokio::time::sleep(Duration::from_secs(drain_secs)) => {}
                second_signal = signals.wait_next() => {
                    tracing::info!(
                        signal = second_signal,
                        "received second shutdown signal during drain; exiting immediately"
                    );
                }
            }
        }
    });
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
    if let Some(cp) = control_plane {
        cp.shutdown();
    }
    state.audit.close();
    drop(state);
    match tokio::time::timeout(Duration::from_secs(5), audit_task).await {
        Ok(Ok(())) => {}
        Ok(Err(err)) => tracing::warn!(%err, "audit drain task failed to join during shutdown"),
        Err(_) => tracing::warn!("audit drain task timed out after 5s during shutdown"),
    }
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

    #[test]
    fn blank_env_normalization_and_parse_dates_filter_empty_entries() {
        assert_eq!(non_empty_path(None), None);
        assert_eq!(non_empty_path(Some(PathBuf::from(""))), None);
        assert_eq!(non_empty_path(Some(PathBuf::from("   "))), None);
        assert_eq!(
            non_empty_path(Some(PathBuf::from("/tmp/x"))),
            Some(PathBuf::from("/tmp/x"))
        );

        assert_eq!(non_empty_str(None), None);
        assert_eq!(non_empty_str(Some("".to_string())), None);
        assert_eq!(non_empty_str(Some(" \t ".to_string())), None);
        assert_eq!(
            non_empty_str(Some("  tok  ".to_string())),
            Some("tok".to_string())
        );

        let parsed = parse_dates(&[
            "".to_string(),
            "   ".to_string(),
            "2026-12-28".to_string(),
            " ".to_string(),
        ]);
        assert_eq!(
            parsed,
            Ok(vec![
                NaiveDate::from_ymd_opt(2026, 12, 28).unwrap_or(NaiveDate::MIN)
            ])
        );
        assert!(parse_dates(&["not-a-date".to_string()]).is_err());
    }

    #[test]
    fn require_rt_includes_siri_only_and_no_spa_disables_web_dist() {
        assert!(!compute_require_rt(false, false, false, false));
        assert!(compute_require_rt(true, false, false, false));
        assert!(compute_require_rt(false, true, false, false));
        assert!(compute_require_rt(false, false, true, false));
        assert!(compute_require_rt(false, false, false, true));

        assert_eq!(
            normalize_web_dist(true, PathBuf::from("web-app/dist")),
            None
        );
        assert_eq!(normalize_web_dist(false, PathBuf::from("   ")), None);
        assert_eq!(
            normalize_web_dist(false, PathBuf::from("web-app/dist")),
            Some(PathBuf::from("web-app/dist"))
        );
    }

    #[cfg(feature = "control")]
    #[test]
    fn edge_role_on_monolith_build_ignores_all_control_only_options() {
        let parsed = Args::try_parse_from([
            "rtr",
            "--role",
            "edge",
            "--rt-file",
            "local.pb",
            "--rt-url",
            "https://example.com/rt.pb",
            "--rt-etag-file",
            "etag.json",
            "--rt-fallback-url",
            "https://fallback.example.com/rt.pb",
            "--rt-client-cert",
            "c.crt",
            "--rt-client-key",
            "c.key",
            "--openboards-enabled",
            "--openboards-merge-mode",
            "bogus-ignored-in-edge",
            "--rt-siri-url",
            "https://siri.example.com/et",
            "--rt-siri-etag-file",
            "siri_etag.json",
            "--rt-siri-allow-http-host",
            "siri.example.com",
            "--calendar-json",
            "cal.json",
            "--rtrm-bundle",
            "champ.rtrm",
            "--rtrm-pubkey",
            "champ.pub",
            "--rtrm-challenger-bundle",
            "chal.rtrm",
            "--rtrm-challenger-pubkey",
            "chal.pub",
            "--wal-dir",
            "wal",
            "--archive-dir",
            "archive",
            "--no-spa",
            "--drain-secs",
            "15",
        ]);
        let Ok(args) = parsed else {
            assert!(parsed.is_ok(), "unexpected parse error: {:?}", parsed.err());
            return;
        };
        assert_eq!(args.role, Role::Edge);
        assert!(args.no_spa);
        assert_eq!(args.drain_secs, 15);
        let resolved = resolve_control_args(
            &args,
            None,
            args.role.needs_control_features(),
            Some(PathBuf::from("fb.crt")),
            Some(PathBuf::from("fb.key")),
        );
        let Ok(ctrl) = resolved else {
            assert!(
                resolved.is_ok(),
                "edge role must ignore control args: {:?}",
                resolved.err()
            );
            return;
        };
        assert!(ctrl.rt_url.is_none());
        assert!(ctrl.rt_etag_file.is_none());
        assert!(ctrl.rt_fallback_urls.is_empty());
        assert!(ctrl.rt_client_cert.is_none());
        assert!(ctrl.rt_client_key.is_none());
        assert!(!ctrl.openboards_enabled);
        assert!(ctrl.rt_siri_url.is_none());
        assert!(ctrl.rt_siri_etag_file.is_none());
        assert!(ctrl.rt_siri_allow_http_host.is_none());
        assert!(ctrl.calendar_json.is_none());
        assert!(ctrl.rtrm_bundle.is_none());
        assert!(ctrl.rtrm_pubkey.is_none());
        assert!(ctrl.rtrm_challenger_bundle.is_none());
        assert!(ctrl.rtrm_challenger_pubkey.is_none());
        assert!(ctrl.wal_dir.is_none());
        assert!(ctrl.archive_dir.is_none());
        assert_eq!(
            ctrl.forecast_horizon_sec,
            rtr_serve::config::DEFAULT_FORECAST_HORIZON_SEC
        );
        assert_eq!(ctrl.ignored_vars.len(), 16);
    }

    #[test]
    fn clap_accepts_empty_path_values_and_normalizes_them_to_none() {
        let parsed = Args::try_parse_from([
            "rtr",
            "--gtfs-dir",
            "",
            "--rt-file",
            "",
            "--future-gtfs-path",
            "",
            "--transfer-times",
            "",
            "--platform-layouts",
            "",
            "--data-dir",
            "",
            "--web-dist",
            "",
            "--audit-jsonl",
            "",
            #[cfg(feature = "control")]
            "--rt-etag-file",
            #[cfg(feature = "control")]
            "",
            #[cfg(feature = "control")]
            "--rt-client-cert",
            #[cfg(feature = "control")]
            "",
            #[cfg(feature = "control")]
            "--rt-client-key",
            #[cfg(feature = "control")]
            "",
            #[cfg(feature = "control")]
            "--rt-siri-etag-file",
            #[cfg(feature = "control")]
            "",
            #[cfg(feature = "control")]
            "--calendar-json",
            #[cfg(feature = "control")]
            "",
            #[cfg(feature = "control")]
            "--rtrm-bundle",
            #[cfg(feature = "control")]
            "",
            #[cfg(feature = "control")]
            "--rtrm-pubkey",
            #[cfg(feature = "control")]
            "",
            #[cfg(feature = "control")]
            "--rtrm-challenger-bundle",
            #[cfg(feature = "control")]
            "",
            #[cfg(feature = "control")]
            "--rtrm-challenger-pubkey",
            #[cfg(feature = "control")]
            "",
            #[cfg(feature = "control")]
            "--wal-dir",
            #[cfg(feature = "control")]
            "",
            #[cfg(feature = "control")]
            "--archive-dir",
            #[cfg(feature = "control")]
            "",
            #[cfg(feature = "control")]
            "--openboards-stations-file",
            #[cfg(feature = "control")]
            "",
        ]);
        let Ok(args) = parsed else {
            assert!(parsed.is_ok(), "unexpected parse error: {:?}", parsed.err());
            return;
        };
        assert_eq!(non_empty_path(args.gtfs_dir), None);
        assert_eq!(non_empty_path(args.rt_file), None);
        assert_eq!(non_empty_path(args.future_gtfs_path), None);
        assert_eq!(non_empty_path(args.transfer_times), None);
        assert_eq!(non_empty_path(args.platform_layouts), None);
        assert_eq!(non_empty_path(args.data_dir), None);
        assert_eq!(normalize_web_dist(false, args.web_dist), None);
        assert_eq!(non_empty_path(args.audit_jsonl), None);
        #[cfg(feature = "control")]
        {
            assert_eq!(non_empty_path(args.rt_etag_file), None);
            assert_eq!(non_empty_path(args.rt_client_cert), None);
            assert_eq!(non_empty_path(args.rt_client_key), None);
            assert_eq!(non_empty_path(args.rt_siri_etag_file), None);
            assert_eq!(non_empty_path(args.calendar_json), None);
            assert_eq!(non_empty_path(args.rtrm_bundle), None);
            assert_eq!(non_empty_path(args.rtrm_pubkey), None);
            assert_eq!(non_empty_path(args.rtrm_challenger_bundle), None);
            assert_eq!(non_empty_path(args.rtrm_challenger_pubkey), None);
            assert_eq!(non_empty_path(args.wal_dir), None);
            assert_eq!(non_empty_path(args.archive_dir), None);
            assert_eq!(non_empty_path(Some(args.openboards_stations_file)), None);
        }
    }

    #[test]
    fn siri_arg_validation_rejects_orphan_etag_file() {
        assert!(validate_siri_args(None, None).is_ok());
        assert!(validate_siri_args(Some("https://example.com/siri.xml"), None).is_ok());
        assert!(
            validate_siri_args(
                Some("https://example.com/siri.xml"),
                Some(Path::new("siri-etag.json")),
            )
            .is_ok()
        );
        assert_eq!(
            validate_siri_args(None, Some(Path::new("siri-etag.json"))),
            Err("--rt-siri-etag-file requires --rt-siri-url".to_string())
        );
    }

    #[cfg(feature = "control")]
    #[tokio::test]
    async fn run_rejects_orphan_siri_etag_file_before_client_setup() {
        let parsed = Args::try_parse_from([
            "rtr",
            "--openboards-enabled",
            "--rt-siri-etag-file",
            "/tmp/siri-etag.json",
        ]);
        let Ok(args) = parsed else {
            assert!(parsed.is_ok(), "unexpected parse error: {:?}", parsed.err());
            return;
        };
        assert_eq!(
            run(args).await,
            Err("--rt-siri-etag-file requires --rt-siri-url".to_string())
        );
    }

    #[tokio::test]
    async fn shutdown_watcher_registers_once_and_remains_reusable() {
        let mut watcher = ShutdownWatcher::new();
        #[cfg(unix)]
        {
            assert!(watcher.sigint.is_some());
            assert!(watcher.sigterm.is_some());
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(10), watcher.wait_next())
                .await
                .is_err()
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(10), watcher.wait_next())
                .await
                .is_err()
        );
    }
}
