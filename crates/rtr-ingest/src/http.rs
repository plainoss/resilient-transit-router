#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]
//! Production conditional-GET HTTP fetcher for GTFS static `.zip` archives and
//! GTFS-RT protobuf feeds.
//!
//! Security and reliability guarantees:
//! - Uses `reqwest` with `rustls-tls` only (zero OpenSSL / native-tls).
//! - Enforces HTTPS for all non-loopback targets (including every redirect hop).
//! - Streams response bodies with a hard `max_bytes + 1` cap to prevent OOM.
//! - Retries `429`, `5xx`, and transient network errors with exponential backoff
//!   + bounded jitter, respecting numeric `Retry-After` headers (capped at 60s).
//! - Always computes SHA-256 hex on `200` bodies so callers can pin
//!   `last_entity_change_ts` to payload content hashes (catching frozen HTTP 200 feeds).
//! - Persists cache metadata (`ETag`, `Last-Modified`, last SHA-256) and writes
//!   static GTFS `.zip` refreshes atomically (`PID/nonce .tmp -> sync_all -> rename`).

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use flate2::read::GzDecoder;
use reqwest::header::{
    ACCEPT_ENCODING, CONTENT_ENCODING, ETAG, HeaderMap, HeaderValue, IF_MODIFIED_SINCE,
    IF_NONE_MATCH, LAST_MODIFIED, RETRY_AFTER, USER_AGENT,
};
use reqwest::redirect::Policy as RedirectPolicy;
use reqwest::{Client, Identity, StatusCode};
use rtr_core::EpochSec;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use url::{Host, Url};

use crate::health::HealthCounters;

/// Default TCP/TLS connect timeout.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Default overall per-attempt request timeout.
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Recommended per-attempt request timeout for slow EU SIRI-ET feeds (e.g. `has-a.name`).
pub const DEFAULT_SIRI_REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
/// Default hard maximum response body size (`64 MiB`).
pub const DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Recommended maximum wire response body size for large SIRI-ET feeds (`96 MiB`).
pub const DEFAULT_SIRI_MAX_BYTES: usize = 96 * 1024 * 1024;
/// Recommended maximum decompressed XML size cap for SIRI-ET feeds (`32 MiB`).
pub const DEFAULT_SIRI_MAX_DECOMPRESSED_BYTES: usize = 32 * 1024 * 1024;
/// Default number of retries after the initial attempt.
pub const DEFAULT_MAX_RETRIES: u32 = 3;
/// Default exponential backoff base duration.
pub const DEFAULT_BASE_BACKOFF: Duration = Duration::from_millis(250);
/// Hard upper bound for `Retry-After` and exponential backoff sleeps.
pub const MAX_RETRY_BACKOFF: Duration = Duration::from_secs(60);

const MAX_REDIRECT_HOPS: usize = 10;
const MAX_CLIENT_PEM_BYTES: usize = 1024 * 1024;
const ZIP_LOCAL_FILE_MAGIC: &[u8; 4] = b"PK\x03\x04";
const GZIP_MAGIC: &[u8; 2] = &[0x1f, 0x8b];
const GZIP_READ_CHUNK_BYTES: usize = 16 * 1024;
const INITIAL_RESERVE_CAP: usize = 1024 * 1024;

static TMP_NONCE: AtomicU64 = AtomicU64::new(0);

/// Errors returned by conditional HTTP GTFS / GTFS-RT ingestion.
#[derive(Debug, Error)]
pub enum HttpFetchError {
    #[error("invalid feed URL {url:?}: {reason}")]
    InvalidUrl { url: String, reason: String },

    #[error("insecure non-loopback HTTP URL rejected: {url}")]
    InsecureUrl { url: String },

    #[error("invalid HTTP feed configuration: {reason}")]
    InvalidConfig { reason: String },

    #[error("failed to build HTTP client: {0}")]
    ClientBuild(String),

    #[error("HTTP request failed for {url}: {reason}")]
    Request { url: String, reason: String },

    #[error("unexpected HTTP status {status} from {url}")]
    HttpStatus { url: String, status: u16 },

    #[error("response body from {url} exceeded hard limit of {max_bytes} bytes")]
    TooLarge { url: String, max_bytes: usize },

    #[error("failed to decompress gzip payload from {url}: {reason}")]
    Decompress { url: String, reason: String },

    #[error("invalid GTFS zip payload from {url}: {reason}")]
    InvalidZip { url: String, reason: String },

    #[error("cache state file error at {path}: {reason}")]
    StateFile { path: String, reason: String },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("background file task failed: {0}")]
    TaskJoin(String),
}

/// Configuration for a conditional-GET HTTP feed source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpFeedConfig {
    pub url: String,
    pub user_agent: String,
    pub connect_timeout: Duration,
    pub request_timeout: Duration,
    pub max_bytes: usize,
    pub max_retries: u32,
    pub base_backoff: Duration,
    /// Allows plaintext `http://` only for loopback hosts (`localhost`,
    /// `127.0.0.0/8`, `::1`). Non-loopback plaintext HTTP is always rejected
    /// unless the exact host is listed in `allow_insecure_http_hosts`.
    pub allow_http_loopback: bool,
    /// Explicit host-scoped allowlist permitting plaintext `http://` for the
    /// named hosts (e.g. `has-a.name` over IPv6 HTTP).
    ///
    /// Entries must be bare lowercase-normalizable hostnames, IPv4 literals, or
    /// IPv6 literals — **no** schemes, ports, paths, userinfo, or wildcards.
    /// Defaults to empty. The exact same allowlist is enforced on initial URL
    /// validation (primary + fallbacks) and on every redirect hop.
    pub allow_insecure_http_hosts: Vec<String>,
    /// Optional separate hard cap on decompressed gzip payload bytes (protects
    /// against gzip bombs when `max_bytes` is raised for large feeds or when
    /// wire size and expanded XML caps differ). Defaults to `None`, which reuses
    /// `max_bytes`.
    pub max_decompressed_bytes: Option<usize>,
    /// Optional ordered fallback URLs tried if the primary URL fails after
    /// retries (`429`, `5xx`, or transient network error — never on `304`).
    pub fallback_urls: Vec<String>,
    /// Optional PEM-encoded mTLS client certificate path (must be paired with
    /// `client_key_path`). Applied only to the primary URL, never to fallbacks.
    pub client_cert_path: Option<PathBuf>,
    /// Optional PEM-encoded mTLS client private key path (must be paired with
    /// `client_cert_path`). Applied only to the primary URL, never to fallbacks.
    pub client_key_path: Option<PathBuf>,
}

impl HttpFeedConfig {
    /// Creates a config with production defaults for `url` and `user_agent`.
    pub fn new(url: impl Into<String>, user_agent: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            user_agent: user_agent.into(),
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            max_bytes: DEFAULT_MAX_BYTES,
            max_retries: DEFAULT_MAX_RETRIES,
            base_backoff: DEFAULT_BASE_BACKOFF,
            allow_http_loopback: true,
            allow_insecure_http_hosts: Vec::new(),
            max_decompressed_bytes: None,
            fallback_urls: Vec::new(),
            client_cert_path: None,
            client_key_path: None,
        }
    }

    /// Sets the per-feed overall request timeout.
    pub fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    /// Sets the per-feed hard maximum wire response body size in bytes.
    pub fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Sets an explicit hard maximum decompressed gzip payload size in bytes.
    pub fn with_max_decompressed_bytes(mut self, max_decompressed_bytes: usize) -> Self {
        self.max_decompressed_bytes = Some(max_decompressed_bytes);
        self
    }

    /// Adds explicit bare hostnames / IP literals permitted to use plaintext
    /// `http://` (no schemes, ports, paths, userinfo, or wildcards).
    pub fn with_allow_insecure_http_hosts(
        mut self,
        hosts: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.allow_insecure_http_hosts = hosts.into_iter().map(Into::into).collect();
        self
    }

    /// Sets ordered fallback URLs validated with the same HTTPS/loopback policy
    /// as the primary URL.
    pub fn with_fallback_urls(mut self, urls: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.fallback_urls = urls.into_iter().map(Into::into).collect();
        self
    }

    /// Configures optional PEM-encoded mTLS client certificate and private key
    /// paths for the primary feed URL. Fallback URLs use a separate client
    /// without this identity.
    pub fn with_client_identity(
        mut self,
        cert_path: impl Into<PathBuf>,
        key_path: impl Into<PathBuf>,
    ) -> Self {
        self.client_cert_path = Some(cert_path.into());
        self.client_key_path = Some(key_path.into());
        self
    }
}

/// Persisted conditional-GET cache metadata for a single feed.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HttpCacheState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub etag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_modified: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_sha256_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
}

/// Outcome of a single conditional HTTP fetch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HttpFetchOutcome {
    NotModified {
        status: u16,
        fetched_ts: EpochSec,
        etag: Option<String>,
        last_modified: Option<String>,
    },
    Body {
        bytes: Vec<u8>,
        sha256_hex: String,
        status: u16,
        fetched_ts: EpochSec,
        etag: Option<String>,
        last_modified: Option<String>,
    },
}

/// Outcome of a static GTFS `.zip` conditional refresh.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GtfsRefreshOutcome {
    /// Server returned `304 Not Modified`.
    NotModified {
        fetched_ts: EpochSec,
        etag: Option<String>,
        last_modified: Option<String>,
    },
    /// Server returned `200 OK`, but SHA-256 matched the already-saved zip.
    Unchanged {
        fetched_ts: EpochSec,
        sha256_hex: String,
        etag: Option<String>,
        last_modified: Option<String>,
    },
    /// Server returned a new valid zip which was atomically written to `path`.
    Updated {
        path: PathBuf,
        bytes_len: usize,
        sha256_hex: String,
        fetched_ts: EpochSec,
        etag: Option<String>,
        last_modified: Option<String>,
    },
}

impl HttpFetchError {
    /// Returns `true` when the error looks like a network, DNS, timeout, or
    /// IPv6 reachability failure (allowing callers to auto-degrade IPv6-only
    /// feeds such as `has-a.name` on IPv4-only hosts).
    pub fn is_connectivity_or_ipv6_error(&self) -> bool {
        is_connectivity_or_ipv6_error(self)
    }
}

/// Returns `true` if `err` represents a transient connectivity, DNS, timeout,
/// or IPv6 reachability failure rather than a policy, HTTP status, size, or
/// payload parsing error.
pub fn is_connectivity_or_ipv6_error(err: &HttpFetchError) -> bool {
    let HttpFetchError::Request { reason, .. } = err else {
        return false;
    };
    let lower = reason.to_ascii_lowercase();
    [
        "network is unreachable",
        "no route to host",
        "address family not supported",
        "cannot assign requested address",
        "failed to lookup address",
        "name or service not known",
        "nodename nor servname",
        "temporary failure in name resolution",
        "connection refused",
        "connection reset",
        "connection aborted",
        "broken pipe",
        "timed out",
        "timeout",
        "error sending request",
        "enetunreach",
        "ehostunreach",
        "eafnosupport",
        "eaddrnotavail",
        "enonet",
        "connect error",
        "tcp connect",
        "dns error",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum AllowedInsecureHost {
    Domain(String),
    Ipv4(Ipv4Addr),
    Ipv6(Ipv6Addr),
}

impl AllowedInsecureHost {
    fn matches(&self, host: Option<Host<&str>>) -> bool {
        match (self, host) {
            (Self::Domain(allowed), Some(Host::Domain(actual))) => {
                actual.eq_ignore_ascii_case(allowed)
            }
            (Self::Ipv4(allowed), Some(Host::Ipv4(actual))) => *allowed == actual,
            (Self::Ipv6(allowed), Some(Host::Ipv6(actual))) => *allowed == actual,
            _ => false,
        }
    }
}

fn normalize_insecure_http_host(raw: &str) -> Result<AllowedInsecureHost, HttpFetchError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HttpFetchError::InvalidConfig {
            reason: "allow_insecure_http_hosts entry must not be empty".to_string(),
        });
    }
    if trimmed.contains("://")
        || trimmed.contains('/')
        || trimmed.contains('?')
        || trimmed.contains('#')
        || trimmed.contains('@')
        || trimmed.contains('*')
        || trimmed.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(HttpFetchError::InvalidConfig {
            reason: format!(
                "allow_insecure_http_hosts entry {trimmed:?} must be a bare host (no scheme, path, query, userinfo, or wildcard)"
            ),
        });
    }
    if let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let addr = inner
            .parse::<Ipv6Addr>()
            .map_err(|_| HttpFetchError::InvalidConfig {
                reason: format!(
                    "allow_insecure_http_hosts entry {trimmed:?} is not a valid bare IPv6 literal"
                ),
            })?;
        return Ok(AllowedInsecureHost::Ipv6(addr));
    }
    if trimmed.contains('[') || trimmed.contains(']') {
        return Err(HttpFetchError::InvalidConfig {
            reason: format!(
                "allow_insecure_http_hosts entry {trimmed:?} must not include ports or malformed brackets"
            ),
        });
    }
    if trimmed.contains(':') {
        let addr = trimmed.parse::<Ipv6Addr>().map_err(|_| HttpFetchError::InvalidConfig {
            reason: format!(
                "allow_insecure_http_hosts entry {trimmed:?} must not include a port (bare host or IPv6 literal only)"
            ),
        })?;
        return Ok(AllowedInsecureHost::Ipv6(addr));
    }
    if let Ok(addr) = trimmed.parse::<Ipv4Addr>() {
        return Ok(AllowedInsecureHost::Ipv4(addr));
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with('.') || lower.ends_with('.') || lower.contains("..") {
        return Err(HttpFetchError::InvalidConfig {
            reason: format!("allow_insecure_http_hosts entry {trimmed:?} is not a valid hostname"),
        });
    }
    Ok(AllowedInsecureHost::Domain(lower))
}

fn parse_allowed_insecure_http_hosts(
    raw_hosts: &[String],
) -> Result<Arc<[AllowedInsecureHost]>, HttpFetchError> {
    let mut parsed = Vec::with_capacity(raw_hosts.len());
    for raw in raw_hosts {
        let norm = normalize_insecure_http_host(raw)?;
        if !parsed.contains(&norm) {
            parsed.push(norm);
        }
    }
    Ok(Arc::from(parsed))
}

/// Production conditional-GET HTTP client for a single feed endpoint.
#[derive(Debug)]
pub struct HttpConditionalFetcher {
    client: Client,
    /// Separate least-privilege client without mTLS identity for fallback URLs
    /// when the primary client presents a client certificate.
    fallback_client: Option<Client>,
    config: HttpFeedConfig,
    parsed_url: Url,
    parsed_fallback_urls: Vec<Url>,
    user_agent_header: HeaderValue,
    state: HttpCacheState,
    state_path: Option<PathBuf>,
    jitter_counter: u64,
}

impl HttpConditionalFetcher {
    /// Validates `config`, enforces HTTPS / loopback / host-scoped allowlist
    /// policy, and builds a rustls-backed `reqwest::Client`.
    pub fn new(config: HttpFeedConfig) -> Result<Self, HttpFetchError> {
        let allowed_insecure_hosts =
            parse_allowed_insecure_http_hosts(&config.allow_insecure_http_hosts)?;
        let parsed_url = validate_feed_url(
            &config.url,
            config.allow_http_loopback,
            &allowed_insecure_hosts,
        )?;
        let mut parsed_fallback_urls = Vec::with_capacity(config.fallback_urls.len());
        for fb in &config.fallback_urls {
            parsed_fallback_urls.push(validate_feed_url(
                fb,
                config.allow_http_loopback,
                &allowed_insecure_hosts,
            )?);
        }
        if config.max_bytes == 0 {
            return Err(HttpFetchError::InvalidConfig {
                reason: "max_bytes must be > 0".to_string(),
            });
        }
        if config.max_decompressed_bytes == Some(0) {
            return Err(HttpFetchError::InvalidConfig {
                reason: "max_decompressed_bytes must be > 0".to_string(),
            });
        }
        if config.connect_timeout.is_zero() {
            return Err(HttpFetchError::InvalidConfig {
                reason: "connect_timeout must be > 0".to_string(),
            });
        }
        if config.request_timeout.is_zero() {
            return Err(HttpFetchError::InvalidConfig {
                reason: "request_timeout must be > 0".to_string(),
            });
        }
        if config.user_agent.trim().is_empty() {
            return Err(HttpFetchError::InvalidConfig {
                reason: "user_agent must not be empty".to_string(),
            });
        }
        let user_agent_header = HeaderValue::from_str(&config.user_agent).map_err(|e| {
            HttpFetchError::InvalidConfig {
                reason: format!("invalid user_agent header value: {e}"),
            }
        })?;

        let identity = match (
            config.client_cert_path.as_deref(),
            config.client_key_path.as_deref(),
        ) {
            (Some(cert), Some(key)) => Some(load_client_identity(cert, key)?),
            (Some(_), None) => {
                return Err(HttpFetchError::InvalidConfig {
                    reason: "client_cert_path requires client_key_path".to_string(),
                });
            }
            (None, Some(_)) => {
                return Err(HttpFetchError::InvalidConfig {
                    reason: "client_key_path requires client_cert_path".to_string(),
                });
            }
            (None, None) => None,
        };

        let allow_http_loopback = config.allow_http_loopback;
        let has_identity = identity.is_some();
        let primary_origin = has_identity.then(|| parsed_url.origin());
        let mut primary_builder = Client::builder()
            .connect_timeout(config.connect_timeout)
            .timeout(config.request_timeout)
            .redirect(make_redirect_policy(
                allow_http_loopback,
                Arc::clone(&allowed_insecure_hosts),
                primary_origin,
            ));
        if let Some(id) = identity {
            primary_builder = primary_builder.identity(id);
        }
        let client = primary_builder
            .build()
            .map_err(|e| HttpFetchError::ClientBuild(e.to_string()))?;

        let fallback_client = if has_identity && !parsed_fallback_urls.is_empty() {
            Some(
                Client::builder()
                    .connect_timeout(config.connect_timeout)
                    .timeout(config.request_timeout)
                    .redirect(make_redirect_policy(
                        allow_http_loopback,
                        Arc::clone(&allowed_insecure_hosts),
                        None,
                    ))
                    .build()
                    .map_err(|e| HttpFetchError::ClientBuild(e.to_string()))?,
            )
        } else {
            None
        };

        Ok(Self {
            client,
            fallback_client,
            config,
            parsed_url,
            parsed_fallback_urls,
            user_agent_header,
            state: HttpCacheState::default(),
            state_path: None,
            jitter_counter: 0,
        })
    }

    /// Attaches a persistent JSON cache-state file and loads existing state if
    /// the file already exists.
    pub fn with_state_path(mut self, path: impl Into<PathBuf>) -> Result<Self, HttpFetchError> {
        let path = path.into();
        if path.exists() {
            self.state = load_cache_state(&path)?;
        }
        self.state_path = Some(path);
        Ok(self)
    }

    /// Returns the fetcher configuration.
    pub fn config(&self) -> &HttpFeedConfig {
        &self.config
    }

    /// Returns the cached `ETag`, if any.
    pub fn etag(&self) -> Option<&str> {
        self.state.etag.as_deref()
    }

    /// Returns the cached `Last-Modified`, if any.
    pub fn last_modified(&self) -> Option<&str> {
        self.state.last_modified.as_deref()
    }

    /// Returns the SHA-256 hex digest of the last accepted `200` body, if any.
    pub fn last_sha256_hex(&self) -> Option<&str> {
        self.state.last_sha256_hex.as_deref()
    }

    /// Persists current cache metadata atomically when a `state_path` is set.
    pub fn persist_state(&self) -> Result<(), HttpFetchError> {
        let Some(path) = &self.state_path else {
            return Ok(());
        };
        save_cache_state(path, &self.state)
    }

    /// Performs a conditional `GET` request with retries, backoff, gzip
    /// decompression, hard size capping, primary-to-fallback failover, and
    /// SHA-256 hashing over the decompressed payload.
    pub async fn fetch(&mut self) -> Result<HttpFetchOutcome, HttpFetchError> {
        let (outcome, pending) = self.fetch_checked(true, |_| Ok(())).await?;
        if let Some(commit) = pending {
            self.commit_body_state(commit)?;
        }
        Ok(outcome)
    }

    /// Commits cache metadata from a validated `200` body and persists state.
    fn commit_body_state(&mut self, pending: PendingStateCommit) -> Result<(), HttpFetchError> {
        self.state.etag = pending.etag;
        self.state.last_modified = pending.last_modified;
        self.state.last_sha256_hex = Some(pending.sha256_hex);
        self.state.source_url = Some(pending.source_url);
        self.persist_state()
    }

    /// Performs a conditional `GET` with optional fallback failover and runs
    /// `validate_body` without committing cache headers or persisting state for
    /// a `200` response; callers commit via [`Self::commit_body_state`] once
    /// downstream processing succeeds.
    async fn fetch_checked<F>(
        &mut self,
        allow_gzip_magic: bool,
        validate_body: F,
    ) -> Result<(HttpFetchOutcome, Option<PendingStateCommit>), HttpFetchError>
    where
        F: FnOnce(&[u8]) -> Result<(), HttpFetchError>,
    {
        let mut candidates: Vec<(Url, String)> =
            Vec::with_capacity(1 + self.parsed_fallback_urls.len());
        candidates.push((self.parsed_url.clone(), self.config.url.clone()));
        for (parsed, raw) in self
            .parsed_fallback_urls
            .iter()
            .zip(self.config.fallback_urls.iter())
        {
            candidates.push((parsed.clone(), raw.clone()));
        }

        let mut last_err: Option<HttpFetchError> = None;
        let mut validate_opt = Some(validate_body);

        for (idx, (candidate_url, raw_url)) in candidates.into_iter().enumerate() {
            let redacted = redact_url_for_log(&raw_url);
            let is_primary = idx == 0;
            let send_conditional = is_primary
                && self
                    .state
                    .source_url
                    .as_deref()
                    .is_none_or(|s| s == raw_url.as_str());

            match self
                .fetch_single_url(
                    &candidate_url,
                    &redacted,
                    is_primary,
                    send_conditional,
                    allow_gzip_magic,
                )
                .await
            {
                Ok(SingleFetchResult::NotModified {
                    status,
                    fetched_ts,
                    etag,
                    last_modified,
                }) => {
                    return Ok((
                        HttpFetchOutcome::NotModified {
                            status,
                            fetched_ts,
                            etag,
                            last_modified,
                        },
                        None,
                    ));
                }
                Ok(SingleFetchResult::Body {
                    bytes,
                    sha256_hex,
                    status,
                    fetched_ts,
                    etag,
                    last_modified,
                }) => {
                    if let Some(validator) = validate_opt.take() {
                        validator(&bytes)?;
                    }
                    let pending = PendingStateCommit {
                        etag: etag.clone(),
                        last_modified: last_modified.clone(),
                        sha256_hex: sha256_hex.clone(),
                        source_url: raw_url,
                    };
                    return Ok((
                        HttpFetchOutcome::Body {
                            bytes,
                            sha256_hex,
                            status,
                            fetched_ts,
                            etag,
                            last_modified,
                        },
                        Some(pending),
                    ));
                }
                Err(err) if is_failover_eligible(&err) => {
                    last_err = Some(err);
                    continue;
                }
                Err(err) => return Err(err),
            }
        }

        Err(last_err.unwrap_or_else(|| HttpFetchError::Request {
            url: redact_url_for_log(&self.config.url),
            reason: "no feed URL candidates available".to_string(),
        }))
    }

    async fn fetch_single_url(
        &mut self,
        target_url: &Url,
        redacted_url: &str,
        use_primary_client: bool,
        send_conditional: bool,
        allow_gzip_magic: bool,
    ) -> Result<SingleFetchResult, HttpFetchError> {
        let mut attempt: u32 = 0;
        let max_retries = self.config.max_retries;
        let client = if use_primary_client {
            self.client.clone()
        } else {
            self.fallback_client
                .clone()
                .unwrap_or_else(|| self.client.clone())
        };

        loop {
            let mut req = client
                .get(target_url.clone())
                .header(USER_AGENT, self.user_agent_header.clone())
                .header(ACCEPT_ENCODING, HeaderValue::from_static("gzip"));

            if send_conditional {
                if let Some(etag) = self.state.etag.as_deref() {
                    req = req.header(IF_NONE_MATCH, etag);
                }
                if let Some(last_mod) = self.state.last_modified.as_deref() {
                    req = req.header(IF_MODIFIED_SINCE, last_mod);
                }
            }

            let resp = match req.send().await {
                Ok(r) => r,
                Err(err) => {
                    if attempt < max_retries && is_retryable_reqwest_error(&err) {
                        let delay = self.compute_backoff(attempt, None);
                        tokio::time::sleep(delay).await;
                        attempt = attempt.saturating_add(1);
                        continue;
                    }
                    return Err(HttpFetchError::Request {
                        url: redacted_url.to_string(),
                        reason: err.without_url().to_string(),
                    });
                }
            };

            let status = resp.status();
            let fetched_ts = now_epoch_sec();

            if status == StatusCode::NOT_MODIFIED {
                let mut changed = false;
                if let Some(new_etag) = header_string(resp.headers(), ETAG)
                    && self.state.etag.as_deref() != Some(new_etag.as_str())
                {
                    self.state.etag = Some(new_etag);
                    changed = true;
                }
                if let Some(new_lm) = header_string(resp.headers(), LAST_MODIFIED)
                    && self.state.last_modified.as_deref() != Some(new_lm.as_str())
                {
                    self.state.last_modified = Some(new_lm);
                    changed = true;
                }
                if changed {
                    self.persist_state()?;
                }
                return Ok(SingleFetchResult::NotModified {
                    status: status.as_u16(),
                    fetched_ts,
                    etag: self.state.etag.clone(),
                    last_modified: self.state.last_modified.clone(),
                });
            }

            if is_retryable_status(status) {
                if attempt < max_retries {
                    let retry_after = parse_retry_after_seconds(resp.headers());
                    let delay = self.compute_backoff(attempt, retry_after);
                    drop(resp);
                    tokio::time::sleep(delay).await;
                    attempt = attempt.saturating_add(1);
                    continue;
                }
                return Err(HttpFetchError::HttpStatus {
                    url: redacted_url.to_string(),
                    status: status.as_u16(),
                });
            }

            if status != StatusCode::OK {
                return Err(HttpFetchError::HttpStatus {
                    url: redacted_url.to_string(),
                    status: status.as_u16(),
                });
            }

            let resp_etag = header_string(resp.headers(), ETAG);
            let resp_last_modified = header_string(resp.headers(), LAST_MODIFIED);
            let is_gzip_header = has_gzip_content_encoding(resp.headers());

            let raw_bytes = match read_body_capped(resp, self.config.max_bytes, redacted_url).await
            {
                Ok(b) => b,
                Err(HttpFetchError::TooLarge { url, max_bytes }) => {
                    return Err(HttpFetchError::TooLarge { url, max_bytes });
                }
                Err(HttpFetchError::Request { url, reason }) => {
                    if attempt < max_retries {
                        let delay = self.compute_backoff(attempt, None);
                        tokio::time::sleep(delay).await;
                        attempt = attempt.saturating_add(1);
                        continue;
                    }
                    return Err(HttpFetchError::Request { url, reason });
                }
                Err(other) => return Err(other),
            };

            let should_gunzip =
                is_gzip_header || (allow_gzip_magic && raw_bytes.starts_with(GZIP_MAGIC));
            let max_decompressed = self
                .config
                .max_decompressed_bytes
                .unwrap_or(self.config.max_bytes);
            let bytes = if should_gunzip {
                decompress_gzip_capped(&raw_bytes, max_decompressed, redacted_url)?
            } else {
                raw_bytes
            };

            let sha256_hex = HealthCounters::payload_hash(&bytes);
            return Ok(SingleFetchResult::Body {
                bytes,
                sha256_hex,
                status: status.as_u16(),
                fetched_ts,
                etag: resp_etag,
                last_modified: resp_last_modified,
            });
        }
    }

    fn compute_backoff(&mut self, attempt: u32, retry_after_sec: Option<u64>) -> Duration {
        if let Some(secs) = retry_after_sec {
            return Duration::from_secs(secs.min(MAX_RETRY_BACKOFF.as_secs()));
        }

        let shift = attempt.min(16);
        let factor = 1u32 << shift;
        let base = self
            .config
            .base_backoff
            .saturating_mul(factor)
            .min(MAX_RETRY_BACKOFF);

        let jitter_range_nanos = base.as_nanos() / 4;
        if jitter_range_nanos == 0 {
            return base;
        }
        let sample = u128::from(self.next_jitter_u64());
        let jitter_nanos = (sample % jitter_range_nanos.saturating_add(1)) as u64;
        base.saturating_add(Duration::from_nanos(jitter_nanos))
            .min(MAX_RETRY_BACKOFF)
    }

    fn next_jitter_u64(&mut self) -> u64 {
        self.jitter_counter = self.jitter_counter.wrapping_add(1);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.subsec_nanos() as u64)
            .unwrap_or(0);
        let mut x = self
            .jitter_counter
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(nanos)
            .wrapping_add(u64::from(std::process::id()));
        // SplitMix64 finalizer for well-spread jitter without extra crates.
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
}

#[derive(Debug, Clone)]
struct PendingStateCommit {
    etag: Option<String>,
    last_modified: Option<String>,
    sha256_hex: String,
    source_url: String,
}

enum SingleFetchResult {
    NotModified {
        status: u16,
        fetched_ts: EpochSec,
        etag: Option<String>,
        last_modified: Option<String>,
    },
    Body {
        bytes: Vec<u8>,
        sha256_hex: String,
        status: u16,
        fetched_ts: EpochSec,
        etag: Option<String>,
        last_modified: Option<String>,
    },
}

/// Conditional-GET refresher for static GTFS `.zip` feeds.
///
/// Validates the ZIP local-file header magic (`PK\x03\x04`) before committing
/// cache headers, compares SHA-256 against the last written archive, and writes
/// updated payloads atomically (`PID/nonce .tmp -> sync_all -> rename`).
#[derive(Debug)]
pub struct HttpGtfsFetcher {
    inner: HttpConditionalFetcher,
    output_path: PathBuf,
}

impl HttpGtfsFetcher {
    /// Creates a static GTFS zip refresher writing to `output_path`.
    pub fn new(inner: HttpConditionalFetcher, output_path: impl Into<PathBuf>) -> Self {
        Self {
            inner,
            output_path: output_path.into(),
        }
    }

    /// Returns the destination `.zip` path.
    pub fn output_path(&self) -> &Path {
        &self.output_path
    }

    /// Returns a reference to the underlying conditional fetcher.
    pub fn fetcher(&self) -> &HttpConditionalFetcher {
        &self.inner
    }

    /// Performs a conditional refresh of the GTFS `.zip` file.
    pub async fn refresh(&mut self) -> Result<GtfsRefreshOutcome, HttpFetchError> {
        let prev_sha = self.inner.last_sha256_hex().map(str::to_owned);
        let url_for_err = redact_url_for_log(&self.inner.config().url);

        // For ZIP archives, only gunzip when Content-Encoding explicitly says gzip
        // (never sniff magic bytes).
        let (outcome, pending) = self
            .inner
            .fetch_checked(false, |bytes| validate_zip_magic(bytes, &url_for_err))
            .await?;

        match outcome {
            HttpFetchOutcome::NotModified {
                fetched_ts,
                etag,
                last_modified,
                ..
            } => Ok(GtfsRefreshOutcome::NotModified {
                fetched_ts,
                etag,
                last_modified,
            }),
            HttpFetchOutcome::Body {
                bytes,
                sha256_hex,
                fetched_ts,
                etag,
                last_modified,
                ..
            } => {
                if prev_sha.as_deref() == Some(sha256_hex.as_str()) && self.output_path.exists() {
                    if let Some(commit) = pending {
                        self.inner.commit_body_state(commit)?;
                    }
                    return Ok(GtfsRefreshOutcome::Unchanged {
                        fetched_ts,
                        sha256_hex,
                        etag,
                        last_modified,
                    });
                }

                let bytes_len = bytes.len();
                let dest = self.output_path.clone();
                let dest_for_task = dest.clone();
                tokio::task::spawn_blocking(move || atomic_write_file(&dest_for_task, &bytes))
                    .await
                    .map_err(|e| HttpFetchError::TaskJoin(e.to_string()))??;

                if let Some(commit) = pending {
                    self.inner.commit_body_state(commit)?;
                }

                Ok(GtfsRefreshOutcome::Updated {
                    path: dest,
                    bytes_len,
                    sha256_hex,
                    fetched_ts,
                    etag,
                    last_modified,
                })
            }
        }
    }
}

fn is_redirect_target_allowed(
    target: &Url,
    allow_http_loopback: bool,
    allowed_insecure_http_hosts: &[AllowedInsecureHost],
    same_origin: Option<&url::Origin>,
) -> Result<(), &'static str> {
    if !is_url_allowed(target, allow_http_loopback, allowed_insecure_http_hosts) {
        return Err("redirect to insecure non-allowlisted HTTP URL rejected");
    }
    if let Some(origin) = same_origin
        && target.origin() != *origin
    {
        return Err("cross-origin redirect rejected when mTLS client identity is configured");
    }
    Ok(())
}

fn make_redirect_policy(
    allow_http_loopback: bool,
    allowed_insecure_http_hosts: Arc<[AllowedInsecureHost]>,
    same_origin: Option<url::Origin>,
) -> RedirectPolicy {
    RedirectPolicy::custom(move |attempt| {
        if attempt.previous().len() >= MAX_REDIRECT_HOPS {
            return attempt.error("too many redirects");
        }
        if let Err(reason) = is_redirect_target_allowed(
            attempt.url(),
            allow_http_loopback,
            &allowed_insecure_http_hosts,
            same_origin.as_ref(),
        ) {
            return attempt.error(reason);
        }
        attempt.follow()
    })
}

fn read_pem_bounded(path: &Path, label: &str) -> Result<Vec<u8>, HttpFetchError> {
    if path.as_os_str().is_empty() {
        return Err(HttpFetchError::InvalidConfig {
            reason: format!("mTLS {label} path must not be empty"),
        });
    }
    let file = File::open(path).map_err(|e| HttpFetchError::InvalidConfig {
        reason: format!("failed to open mTLS {label} file {}: {e}", path.display()),
    })?;
    let mut buf = Vec::new();
    let max_plus_one = (MAX_CLIENT_PEM_BYTES as u64).saturating_add(1);
    file.take(max_plus_one)
        .read_to_end(&mut buf)
        .map_err(|e| HttpFetchError::InvalidConfig {
            reason: format!("failed to read mTLS {label} file {}: {e}", path.display()),
        })?;
    if buf.len() > MAX_CLIENT_PEM_BYTES {
        return Err(HttpFetchError::InvalidConfig {
            reason: format!(
                "mTLS {label} file {} exceeds maximum size of {MAX_CLIENT_PEM_BYTES} bytes",
                path.display()
            ),
        });
    }
    if buf.iter().all(|b| b.is_ascii_whitespace()) {
        return Err(HttpFetchError::InvalidConfig {
            reason: format!("mTLS {label} file {} is empty", path.display()),
        });
    }
    Ok(buf)
}

fn load_client_identity(cert_path: &Path, key_path: &Path) -> Result<Identity, HttpFetchError> {
    let cert_bytes = read_pem_bounded(cert_path, "client cert")?;
    let key_bytes = read_pem_bounded(key_path, "client key")?;

    let mut pem_buf = Vec::with_capacity(
        cert_bytes
            .len()
            .saturating_add(key_bytes.len())
            .saturating_add(1),
    );
    pem_buf.extend_from_slice(&cert_bytes);
    if !pem_buf.ends_with(b"\n") {
        pem_buf.push(b'\n');
    }
    pem_buf.extend_from_slice(&key_bytes);

    // Deliberately drop the raw reqwest error so PEM bytes can never leak into logs.
    Identity::from_pem(&pem_buf).map_err(|_| {
        HttpFetchError::ClientBuild(
            "invalid mTLS client identity PEM (expected certificate and private key in PEM format)"
                .to_string(),
        )
    })
}

fn validate_feed_url(
    raw_url: &str,
    allow_http_loopback: bool,
    allowed_insecure_http_hosts: &[AllowedInsecureHost],
) -> Result<Url, HttpFetchError> {
    let redacted = redact_url_for_log(raw_url);
    let parsed = Url::parse(raw_url).map_err(|e| HttpFetchError::InvalidUrl {
        url: redacted.clone(),
        reason: e.to_string(),
    })?;
    if !is_url_allowed(&parsed, allow_http_loopback, allowed_insecure_http_hosts) {
        return Err(HttpFetchError::InsecureUrl { url: redacted });
    }
    Ok(parsed)
}

/// Strips userinfo, query parameters, and fragments before logging/error output
/// so tokens or API keys embedded in feed URLs are never leaked.
fn redact_url_for_log(raw_url: &str) -> String {
    let Ok(mut parsed) = Url::parse(raw_url) else {
        return "<invalid-url>".to_string();
    };
    let _ = parsed.set_username("");
    let _ = parsed.set_password(None);
    parsed.set_query(None);
    parsed.set_fragment(None);
    parsed.to_string()
}

fn is_failover_eligible(err: &HttpFetchError) -> bool {
    match err {
        HttpFetchError::Request { .. } => true,
        HttpFetchError::HttpStatus { status, .. } => {
            *status == StatusCode::TOO_MANY_REQUESTS.as_u16() || *status >= 500
        }
        _ => false,
    }
}

fn has_gzip_content_encoding(headers: &HeaderMap) -> bool {
    headers
        .get_all(CONTENT_ENCODING)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(','))
        .any(|tok| {
            let t = tok.trim();
            t.eq_ignore_ascii_case("gzip") || t.eq_ignore_ascii_case("x-gzip")
        })
}

fn decompress_gzip_capped(
    compressed: &[u8],
    max_bytes: usize,
    url: &str,
) -> Result<Vec<u8>, HttpFetchError> {
    let mut decoder = GzDecoder::new(compressed);
    let mut out = Vec::new();
    let mut chunk = [0u8; GZIP_READ_CHUNK_BYTES];
    loop {
        let remaining_allowed = max_bytes.saturating_sub(out.len()).saturating_add(1);
        let to_read = chunk.len().min(remaining_allowed);
        let Some(slice) = chunk.get_mut(..to_read) else {
            return Err(HttpFetchError::TooLarge {
                url: url.to_string(),
                max_bytes,
            });
        };
        let n = decoder
            .read(slice)
            .map_err(|e| HttpFetchError::Decompress {
                url: url.to_string(),
                reason: e.to_string(),
            })?;
        if n == 0 {
            break;
        }
        let Some(read_bytes) = chunk.get(..n) else {
            return Err(HttpFetchError::Decompress {
                url: url.to_string(),
                reason: "short buffer slice error".to_string(),
            });
        };
        let next_len = out.len().saturating_add(n);
        if next_len > max_bytes {
            return Err(HttpFetchError::TooLarge {
                url: url.to_string(),
                max_bytes,
            });
        }
        out.extend_from_slice(read_bytes);
    }
    Ok(out)
}

fn is_url_allowed(
    url: &Url,
    allow_http_loopback: bool,
    allowed_insecure_http_hosts: &[AllowedInsecureHost],
) -> bool {
    match url.scheme() {
        "https" => url.host().is_some(),
        "http" => {
            (allow_http_loopback && is_loopback_host(url.host()))
                || allowed_insecure_http_hosts
                    .iter()
                    .any(|allowed| allowed.matches(url.host()))
        }
        _ => false,
    }
}

fn is_loopback_host(host: Option<Host<&str>>) -> bool {
    match host {
        Some(Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        Some(Host::Ipv4(addr)) => addr.is_loopback(),
        Some(Host::Ipv6(addr)) => addr.is_loopback(),
        None => false,
    }
}

fn is_retryable_status(status: StatusCode) -> bool {
    status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error()
}

fn is_retryable_reqwest_error(err: &reqwest::Error) -> bool {
    !err.is_redirect()
        && !err.is_builder()
        && (err.is_timeout() || err.is_connect() || err.is_request() || err.is_body())
}

fn header_string(headers: &HeaderMap, name: reqwest::header::HeaderName) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn parse_retry_after_seconds(headers: &HeaderMap) -> Option<u64> {
    let raw = headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let secs = raw.parse::<u64>().ok()?;
    Some(secs.min(MAX_RETRY_BACKOFF.as_secs()))
}

async fn read_body_capped(
    mut resp: reqwest::Response,
    max_bytes: usize,
    url: &str,
) -> Result<Vec<u8>, HttpFetchError> {
    let hard_cap = max_bytes.saturating_add(1);
    if let Some(len) = resp.content_length()
        && len > max_bytes as u64
    {
        return Err(HttpFetchError::TooLarge {
            url: url.to_string(),
            max_bytes,
        });
    }

    let initial_cap = resp
        .content_length()
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0)
        .min(max_bytes)
        .min(INITIAL_RESERVE_CAP);
    let mut out = Vec::with_capacity(initial_cap);

    while let Some(chunk) = resp.chunk().await.map_err(|e| HttpFetchError::Request {
        url: url.to_string(),
        reason: e.without_url().to_string(),
    })? {
        let next_len = out.len().saturating_add(chunk.len());
        if next_len >= hard_cap {
            return Err(HttpFetchError::TooLarge {
                url: url.to_string(),
                max_bytes,
            });
        }
        out.extend_from_slice(&chunk);
    }

    Ok(out)
}

fn validate_zip_magic(bytes: &[u8], url: &str) -> Result<(), HttpFetchError> {
    if !bytes.starts_with(ZIP_LOCAL_FILE_MAGIC) {
        return Err(HttpFetchError::InvalidZip {
            url: url.to_string(),
            reason: "missing PK\\x03\\x04 local file header magic".to_string(),
        });
    }
    Ok(())
}

fn load_cache_state(path: &Path) -> Result<HttpCacheState, HttpFetchError> {
    let raw = fs::read_to_string(path).map_err(|e| HttpFetchError::StateFile {
        path: path.display().to_string(),
        reason: e.to_string(),
    })?;
    serde_json::from_str(&raw).map_err(|e| HttpFetchError::StateFile {
        path: path.display().to_string(),
        reason: e.to_string(),
    })
}

fn save_cache_state(path: &Path, state: &HttpCacheState) -> Result<(), HttpFetchError> {
    let json = serde_json::to_vec_pretty(state).map_err(|e| HttpFetchError::StateFile {
        path: path.display().to_string(),
        reason: e.to_string(),
    })?;
    atomic_write_file(path, &json).map_err(|e| HttpFetchError::StateFile {
        path: path.display().to_string(),
        reason: e.to_string(),
    })
}

fn atomic_write_file(dest: &Path, bytes: &[u8]) -> Result<(), std::io::Error> {
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;

    let file_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("payload");
    let pid = std::process::id();
    let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let ts_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = parent.join(format!(".{file_name}.{pid}.{ts_nanos}.{nonce}.tmp"));

    let write_res = (|| -> Result<(), std::io::Error> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, dest)?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

fn now_epoch_sec() -> EpochSec {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
        .unwrap_or(0);
    EpochSec::new(secs)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::time::Instant;

    #[derive(Debug, Clone)]
    struct RecordedRequest {
        raw_head: String,
    }

    impl RecordedRequest {
        fn header(&self, name: &str) -> Option<String> {
            let needle = format!("{}:", name.to_ascii_lowercase());
            for line in self.raw_head.lines().skip(1) {
                let lower = line.to_ascii_lowercase();
                if lower.starts_with(&needle) {
                    return Some(line[needle.len()..].trim().to_string());
                }
            }
            None
        }
    }

    struct ScriptedResponse {
        status_line: &'static str,
        headers: Vec<(&'static str, &'static str)>,
        body: Vec<u8>,
    }

    async fn spawn_test_server(
        responses: Vec<ScriptedResponse>,
    ) -> (String, Arc<Mutex<Vec<RecordedRequest>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_bg = Arc::clone(&recorded);
        let queue = Arc::new(Mutex::new(std::collections::VecDeque::from(responses)));

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = Vec::new();
                let mut chunk = [0u8; 1024];
                loop {
                    match sock.read(&mut chunk).await {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.extend_from_slice(&chunk[..n]);
                            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                let raw_head = String::from_utf8_lossy(&buf).to_string();
                recorded_bg
                    .lock()
                    .unwrap()
                    .push(RecordedRequest { raw_head });

                let Some(resp) = queue.lock().unwrap().pop_front() else {
                    break;
                };
                let mut head = format!(
                    "HTTP/1.1 {}\r\nContent-Length: {}\r\nConnection: close\r\n",
                    resp.status_line,
                    resp.body.len()
                );
                for (k, v) in resp.headers {
                    head.push_str(&format!("{k}: {v}\r\n"));
                }
                head.push_str("\r\n");
                let _ = sock.write_all(head.as_bytes()).await;
                if !resp.body.is_empty() {
                    let _ = sock.write_all(&resp.body).await;
                }
                let _ = sock.shutdown().await;
            }
        });

        (format!("http://127.0.0.1:{}/feed", addr.port()), recorded)
    }

    fn temp_test_dir(label: &str) -> PathBuf {
        let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rtr-ingest-http-{label}-{}-{nonce}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn fetch_200_saves_etag_and_304_sends_if_none_match() {
        let body = b"gtfs-rt-bytes-v1".to_vec();
        let expected_sha = HealthCounters::payload_hash(&body);
        let (url, recorded) = spawn_test_server(vec![
            ScriptedResponse {
                status_line: "200 OK",
                headers: vec![
                    ("ETag", "\"etag-v1\""),
                    ("Last-Modified", "Tue, 22 Dec 2026 12:00:00 GMT"),
                ],
                body: body.clone(),
            },
            ScriptedResponse {
                status_line: "304 Not Modified",
                headers: vec![("ETag", "\"etag-v1\"")],
                body: Vec::new(),
            },
        ])
        .await;

        let dir = temp_test_dir("cond-get");
        let state_path = dir.join("state.json");
        let mut cfg = HttpFeedConfig::new(url.clone(), "rtr-test-agent/1.0");
        cfg.base_backoff = Duration::from_millis(10);
        let mut fetcher = HttpConditionalFetcher::new(cfg.clone())
            .unwrap()
            .with_state_path(&state_path)
            .unwrap();

        let first = fetcher.fetch().await.unwrap();
        match first {
            HttpFetchOutcome::Body {
                bytes,
                sha256_hex,
                status,
                etag,
                last_modified,
                ..
            } => {
                assert_eq!(status, 200);
                assert_eq!(bytes, body);
                assert_eq!(sha256_hex, expected_sha);
                assert_eq!(etag.as_deref(), Some("\"etag-v1\""));
                assert_eq!(
                    last_modified.as_deref(),
                    Some("Tue, 22 Dec 2026 12:00:00 GMT")
                );
            }
            other => panic!("expected Body, got {other:?}"),
        }

        // Reload state from disk into a fresh fetcher to prove atomic persistence.
        let mut reloaded = HttpConditionalFetcher::new(cfg)
            .unwrap()
            .with_state_path(&state_path)
            .unwrap();
        assert_eq!(reloaded.etag(), Some("\"etag-v1\""));

        let second = reloaded.fetch().await.unwrap();
        match second {
            HttpFetchOutcome::NotModified {
                status,
                etag,
                last_modified,
                ..
            } => {
                assert_eq!(status, 304);
                assert_eq!(etag.as_deref(), Some("\"etag-v1\""));
                assert_eq!(
                    last_modified.as_deref(),
                    Some("Tue, 22 Dec 2026 12:00:00 GMT")
                );
            }
            other => panic!("expected NotModified, got {other:?}"),
        }

        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert_eq!(
            reqs[0].header("user-agent").as_deref(),
            Some("rtr-test-agent/1.0")
        );
        assert_eq!(reqs[0].header("if-none-match"), None);
        assert_eq!(
            reqs[1].header("if-none-match").as_deref(),
            Some("\"etag-v1\"")
        );
        assert_eq!(
            reqs[1].header("if-modified-since").as_deref(),
            Some("Tue, 22 Dec 2026 12:00:00 GMT")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn retries_on_500_with_backoff_then_succeeds() {
        let (url, recorded) = spawn_test_server(vec![
            ScriptedResponse {
                status_line: "500 Internal Server Error",
                headers: vec![],
                body: b"oops".to_vec(),
            },
            ScriptedResponse {
                status_line: "200 OK",
                headers: vec![],
                body: b"recovered".to_vec(),
            },
        ])
        .await;

        let mut cfg = HttpFeedConfig::new(url, "rtr-test/1.0");
        cfg.base_backoff = Duration::from_millis(20);
        cfg.max_retries = 2;
        let mut fetcher = HttpConditionalFetcher::new(cfg).unwrap();

        let started = Instant::now();
        let outcome = fetcher.fetch().await.unwrap();
        assert!(started.elapsed() >= Duration::from_millis(18));

        match outcome {
            HttpFetchOutcome::Body { bytes, status, .. } => {
                assert_eq!(status, 200);
                assert_eq!(bytes, b"recovered");
            }
            other => panic!("expected Body, got {other:?}"),
        }
        assert_eq!(recorded.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn retries_on_429_respecting_retry_after_seconds() {
        let (url, recorded) = spawn_test_server(vec![
            ScriptedResponse {
                status_line: "429 Too Many Requests",
                headers: vec![("Retry-After", "1")],
                body: b"slow down".to_vec(),
            },
            ScriptedResponse {
                status_line: "200 OK",
                headers: vec![],
                body: b"ok-after-429".to_vec(),
            },
        ])
        .await;

        let mut cfg = HttpFeedConfig::new(url, "rtr-test/1.0");
        cfg.base_backoff = Duration::from_millis(10);
        cfg.max_retries = 2;
        let mut fetcher = HttpConditionalFetcher::new(cfg).unwrap();

        let started = Instant::now();
        let outcome = fetcher.fetch().await.unwrap();
        assert!(
            started.elapsed() >= Duration::from_millis(900),
            "expected ~1s Retry-After sleep, got {:?}",
            started.elapsed()
        );
        match outcome {
            HttpFetchOutcome::Body { bytes, .. } => assert_eq!(bytes, b"ok-after-429"),
            other => panic!("expected Body, got {other:?}"),
        }
        assert_eq!(recorded.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn rejects_oversize_body_without_oom() {
        let payload = vec![b'A'; 128];
        let (url, _) = spawn_test_server(vec![ScriptedResponse {
            status_line: "200 OK",
            headers: vec![],
            body: payload,
        }])
        .await;

        let mut cfg = HttpFeedConfig::new(url, "rtr-test/1.0");
        cfg.max_bytes = 64;
        let mut fetcher = HttpConditionalFetcher::new(cfg).unwrap();

        let err = fetcher.fetch().await.unwrap_err();
        assert!(matches!(
            err,
            HttpFetchError::TooLarge { max_bytes: 64, .. }
        ));
    }

    #[tokio::test]
    async fn rejects_chunked_oversize_body_without_content_length() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf).await;
                let _ = sock
                    .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
                    .await;
                // Two 40-byte chunks = 80 bytes > 64 cap.
                let _ = sock.write_all(b"28\r\n").await;
                let _ = sock.write_all(&[b'B'; 40]).await;
                let _ = sock.write_all(b"\r\n28\r\n").await;
                let _ = sock.write_all(&[b'C'; 40]).await;
                let _ = sock.write_all(b"\r\n0\r\n\r\n").await;
                let _ = sock.shutdown().await;
            }
        });

        let mut cfg = HttpFeedConfig::new(
            format!("http://127.0.0.1:{}/chunked", addr.port()),
            "rtr-test/1.0",
        );
        cfg.max_bytes = 64;
        let mut fetcher = HttpConditionalFetcher::new(cfg).unwrap();

        let err = fetcher.fetch().await.unwrap_err();
        assert!(matches!(
            err,
            HttpFetchError::TooLarge { max_bytes: 64, .. }
        ));
    }

    #[test]
    fn rejects_non_https_non_loopback_url_even_when_loopback_allowed() {
        let cfg = HttpFeedConfig::new("http://example.com/gtfs.zip", "rtr-test/1.0");
        assert!(cfg.allow_http_loopback);
        let err = HttpConditionalFetcher::new(cfg).unwrap_err();
        assert!(matches!(err, HttpFetchError::InsecureUrl { .. }));

        // HTTPS non-loopback is accepted.
        let https_cfg = HttpFeedConfig::new("https://example.com/gtfs.zip", "rtr-test/1.0");
        assert!(HttpConditionalFetcher::new(https_cfg).is_ok());

        // Plain HTTP loopback is rejected when allow_http_loopback = false.
        let mut strict = HttpFeedConfig::new("http://127.0.0.1:8080/feed", "rtr-test/1.0");
        strict.allow_http_loopback = false;
        assert!(matches!(
            HttpConditionalFetcher::new(strict).unwrap_err(),
            HttpFetchError::InsecureUrl { .. }
        ));
    }

    #[tokio::test]
    async fn identical_200_body_yields_identical_sha256_for_rt_frozen_detection() {
        let body = b"frozen-protobuf-payload".to_vec();
        let (url, _) = spawn_test_server(vec![
            ScriptedResponse {
                status_line: "200 OK",
                headers: vec![],
                body: body.clone(),
            },
            ScriptedResponse {
                status_line: "200 OK",
                headers: vec![],
                body,
            },
        ])
        .await;

        let mut fetcher =
            HttpConditionalFetcher::new(HttpFeedConfig::new(url, "rtr-test/1.0")).unwrap();
        let first = fetcher.fetch().await.unwrap();
        let second = fetcher.fetch().await.unwrap();

        let (sha1, sha2) = match (first, second) {
            (
                HttpFetchOutcome::Body { sha256_hex: s1, .. },
                HttpFetchOutcome::Body { sha256_hex: s2, .. },
            ) => (s1, s2),
            other => panic!("expected two Body outcomes, got {other:?}"),
        };
        assert_eq!(sha1, sha2);

        let mut hc = HealthCounters::new(900);
        let fid = rtr_core::FeedId::new("delfi_rt").unwrap();
        assert!(hc.record_feed_payload_with_hash(fid.clone(), sha1, EpochSec::new(1000), 5));
        assert!(!hc.record_feed_payload_with_hash(fid.clone(), sha2, EpochSec::new(2000), 5));
        assert_eq!(
            hc.snapshot(EpochSec::new(2000)).degraded_reason,
            rtr_core::DegradedReason::RtFrozen
        );
    }

    #[tokio::test]
    async fn gtfs_fetcher_rejects_non_zip_and_atomically_writes_valid_zip() {
        let valid_zip = b"PK\x03\x04\x14\x00\x00\x00\x00\x00synthetic-gtfs".to_vec();
        let (url, _) = spawn_test_server(vec![
            ScriptedResponse {
                status_line: "200 OK",
                headers: vec![("ETag", "\"bad-html\"")],
                body: b"<html>error page</html>".to_vec(),
            },
            ScriptedResponse {
                status_line: "200 OK",
                headers: vec![("ETag", "\"good-zip-1\"")],
                body: valid_zip.clone(),
            },
            ScriptedResponse {
                status_line: "200 OK",
                headers: vec![("ETag", "\"good-zip-1\"")],
                body: valid_zip.clone(),
            },
        ])
        .await;

        let dir = temp_test_dir("gtfs-zip");
        let zip_path = dir.join("fv_free.zip");
        let state_path = dir.join("fv_free.state.json");
        let inner = HttpConditionalFetcher::new(HttpFeedConfig::new(url, "rtr-test/1.0"))
            .unwrap()
            .with_state_path(&state_path)
            .unwrap();
        let mut gtfs = HttpGtfsFetcher::new(inner, &zip_path);

        // Non-zip payload must be rejected WITHOUT writing the file or saving ETag.
        let err = gtfs.refresh().await.unwrap_err();
        assert!(matches!(err, HttpFetchError::InvalidZip { .. }));
        assert!(!zip_path.exists());
        assert_eq!(gtfs.fetcher().etag(), None);

        // Valid zip is written atomically and ETag is saved.
        let updated = gtfs.refresh().await.unwrap();
        match updated {
            GtfsRefreshOutcome::Updated {
                path,
                bytes_len,
                etag,
                ..
            } => {
                assert_eq!(path, zip_path);
                assert_eq!(bytes_len, valid_zip.len());
                assert_eq!(etag.as_deref(), Some("\"good-zip-1\""));
            }
            other => panic!("expected Updated, got {other:?}"),
        }
        assert_eq!(fs::read(&zip_path).unwrap(), valid_zip);

        // Identical SHA-256 on HTTP 200 reports Unchanged (no needless rewrite).
        let unchanged = gtfs.refresh().await.unwrap();
        assert!(matches!(unchanged, GtfsRefreshOutcome::Unchanged { .. }));

        // No leftover .tmp files in destination directory.
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn gtfs_fetcher_does_not_commit_etag_when_disk_write_fails() {
        let valid_zip = b"PK\x03\x04\x14\x00\x00\x00\x00\x00synthetic-gtfs".to_vec();
        let (url, _) = spawn_test_server(vec![ScriptedResponse {
            status_line: "200 OK",
            headers: vec![("ETag", "\"must-not-persist\"")],
            body: valid_zip,
        }])
        .await;

        let dir = temp_test_dir("gtfs-write-fail");
        // Point destination at an existing directory so atomic rename fails.
        let dest_dir = dir.join("is-a-directory");
        fs::create_dir_all(&dest_dir).unwrap();
        let state_path = dir.join("state.json");

        let inner = HttpConditionalFetcher::new(HttpFeedConfig::new(url, "rtr-test/1.0"))
            .unwrap()
            .with_state_path(&state_path)
            .unwrap();
        let mut gtfs = HttpGtfsFetcher::new(inner, &dest_dir);

        assert!(gtfs.refresh().await.is_err());
        assert_eq!(gtfs.fetcher().etag(), None);
        assert!(!state_path.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn retry_after_parser_caps_at_60_and_ignores_non_numeric() {
        let mut h = HeaderMap::new();
        h.insert(RETRY_AFTER, HeaderValue::from_static("120"));
        assert_eq!(parse_retry_after_seconds(&h), Some(60));

        h.insert(RETRY_AFTER, HeaderValue::from_static("7"));
        assert_eq!(parse_retry_after_seconds(&h), Some(7));

        h.insert(
            RETRY_AFTER,
            HeaderValue::from_static("Wed, 21 Oct 2015 07:28:00 GMT"),
        );
        assert_eq!(parse_retry_after_seconds(&h), None);
    }

    fn gzip_bytes(input: &[u8]) -> Vec<u8> {
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(input).unwrap();
        enc.finish().unwrap()
    }

    #[tokio::test]
    async fn sends_accept_encoding_gzip_and_decompresses_with_decoded_sha256() {
        let plain = b"decoded-gtfs-rt-protobuf-payload".to_vec();
        let expected_sha = HealthCounters::payload_hash(&plain);
        let gz = gzip_bytes(&plain);

        let (url, recorded) = spawn_test_server(vec![
            ScriptedResponse {
                status_line: "200 OK",
                headers: vec![("Content-Encoding", "GZIP")],
                body: gz.clone(),
            },
            // Magic-byte gzip detection without Content-Encoding header.
            ScriptedResponse {
                status_line: "200 OK",
                headers: vec![],
                body: gz,
            },
        ])
        .await;

        let mut fetcher =
            HttpConditionalFetcher::new(HttpFeedConfig::new(url, "rtr-test/1.0")).unwrap();

        let first = fetcher.fetch().await.unwrap();
        match first {
            HttpFetchOutcome::Body {
                bytes, sha256_hex, ..
            } => {
                assert_eq!(bytes, plain);
                assert_eq!(sha256_hex, expected_sha);
            }
            other => panic!("expected Body, got {other:?}"),
        }

        let second = fetcher.fetch().await.unwrap();
        match second {
            HttpFetchOutcome::Body {
                bytes, sha256_hex, ..
            } => {
                assert_eq!(bytes, plain);
                assert_eq!(sha256_hex, expected_sha);
            }
            other => panic!("expected Body, got {other:?}"),
        }

        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs[0].header("accept-encoding").as_deref(), Some("gzip"));
        assert_eq!(reqs[1].header("accept-encoding").as_deref(), Some("gzip"));
    }

    #[tokio::test]
    async fn rejects_gzip_bomb_and_corrupt_gzip() {
        let bomb_gz = gzip_bytes(&vec![b'Z'; 4096]);
        assert!(bomb_gz.len() < 128, "test payload should compress tightly");

        let (url, _) = spawn_test_server(vec![
            ScriptedResponse {
                status_line: "200 OK",
                headers: vec![("Content-Encoding", "gzip")],
                body: bomb_gz,
            },
            ScriptedResponse {
                status_line: "200 OK",
                headers: vec![("Content-Encoding", "gzip")],
                body: vec![0x1f, 0x8b, 0x08, 0x00, 0xde, 0xad, 0xbe, 0xef],
            },
        ])
        .await;

        let mut cfg = HttpFeedConfig::new(url, "rtr-test/1.0");
        cfg.max_bytes = 256;
        let mut fetcher = HttpConditionalFetcher::new(cfg).unwrap();

        let err = fetcher.fetch().await.unwrap_err();
        assert!(matches!(
            err,
            HttpFetchError::TooLarge { max_bytes: 256, .. }
        ));

        let err2 = fetcher.fetch().await.unwrap_err();
        assert!(matches!(err2, HttpFetchError::Decompress { .. }));
    }

    #[tokio::test]
    async fn fails_over_to_fallback_on_5xx_but_not_on_304() {
        let (primary_url, primary_reqs) = spawn_test_server(vec![
            ScriptedResponse {
                status_line: "503 Service Unavailable",
                headers: vec![],
                body: b"down".to_vec(),
            },
            ScriptedResponse {
                status_line: "304 Not Modified",
                headers: vec![],
                body: Vec::new(),
            },
        ])
        .await;
        let (fallback_url, fallback_reqs) = spawn_test_server(vec![ScriptedResponse {
            status_line: "200 OK",
            headers: vec![("ETag", "\"fb-etag\"")],
            body: b"from-fallback".to_vec(),
        }])
        .await;

        let mut cfg =
            HttpFeedConfig::new(format!("{primary_url}?token=supersecret"), "rtr-test/1.0")
                .with_fallback_urls([format!("{fallback_url}?api_key=anothersecret")]);
        cfg.max_retries = 0;
        let mut fetcher = HttpConditionalFetcher::new(cfg).unwrap();

        let outcome = fetcher.fetch().await.unwrap();
        match outcome {
            HttpFetchOutcome::Body { bytes, .. } => assert_eq!(bytes, b"from-fallback"),
            other => panic!("expected Body from fallback, got {other:?}"),
        }
        assert_eq!(primary_reqs.lock().unwrap().len(), 1);
        assert_eq!(fallback_reqs.lock().unwrap().len(), 1);

        // Next call hits primary and receives 304 -> must NOT hit fallback again.
        let second = fetcher.fetch().await.unwrap();
        assert!(matches!(second, HttpFetchOutcome::NotModified { .. }));
        assert_eq!(primary_reqs.lock().unwrap().len(), 2);
        assert_eq!(fallback_reqs.lock().unwrap().len(), 1);
        // Primary request must NOT have sent fallback's ETag.
        assert_eq!(
            primary_reqs.lock().unwrap()[1].header("if-none-match"),
            None
        );
    }

    #[tokio::test]
    async fn failover_error_redacts_query_secrets() {
        let (primary_url, _) = spawn_test_server(vec![ScriptedResponse {
            status_line: "500 Internal Server Error",
            headers: vec![],
            body: Vec::new(),
        }])
        .await;
        let (fallback_url, _) = spawn_test_server(vec![ScriptedResponse {
            status_line: "502 Bad Gateway",
            headers: vec![],
            body: Vec::new(),
        }])
        .await;

        let mut cfg = HttpFeedConfig::new(
            format!("{primary_url}?token=SECRET_PRIMARY"),
            "rtr-test/1.0",
        )
        .with_fallback_urls([format!("{fallback_url}?key=SECRET_FALLBACK")]);
        cfg.max_retries = 0;
        let mut fetcher = HttpConditionalFetcher::new(cfg).unwrap();

        let err_msg = fetcher.fetch().await.unwrap_err().to_string();
        assert!(!err_msg.contains("SECRET_PRIMARY"));
        assert!(!err_msg.contains("SECRET_FALLBACK"));
    }

    #[test]
    fn rejects_insecure_fallback_url() {
        let cfg = HttpFeedConfig::new("https://example.com/primary.pb", "rtr-test/1.0")
            .with_fallback_urls(["http://example.com/insecure-fallback.pb"]);
        let err = HttpConditionalFetcher::new(cfg).unwrap_err();
        assert!(matches!(err, HttpFetchError::InsecureUrl { .. }));
    }

    #[tokio::test]
    async fn gtfs_fetcher_does_not_gunzip_by_magic_bytes() {
        let gz_not_labeled = gzip_bytes(b"PK\x03\x04fake-zip");
        let (url, _) = spawn_test_server(vec![ScriptedResponse {
            status_line: "200 OK",
            headers: vec![],
            body: gz_not_labeled,
        }])
        .await;
        let dir = temp_test_dir("gtfs-no-magic-gunzip");
        let inner = HttpConditionalFetcher::new(HttpFeedConfig::new(url, "rtr-test/1.0")).unwrap();
        let mut gtfs = HttpGtfsFetcher::new(inner, dir.join("fv_free.zip"));
        // Without Content-Encoding: gzip, gzip bytes must fail ZIP magic check.
        let err = gtfs.refresh().await.unwrap_err();
        assert!(matches!(err, HttpFetchError::InvalidZip { .. }));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mtls_rejects_missing_companion_cert_or_key() {
        let mut cert_only = HttpFeedConfig::new("https://example.com/rt.pb", "rtr-test/1.0");
        cert_only.client_cert_path = Some(PathBuf::from("/nonexistent/client.crt"));
        let err = HttpConditionalFetcher::new(cert_only).unwrap_err();
        assert!(matches!(err, HttpFetchError::InvalidConfig { .. }));
        assert!(err.to_string().contains("client_key_path"), "got: {err}");

        let mut key_only = HttpFeedConfig::new("https://example.com/rt.pb", "rtr-test/1.0");
        key_only.client_key_path = Some(PathBuf::from("/nonexistent/client.key"));
        let err = HttpConditionalFetcher::new(key_only).unwrap_err();
        assert!(matches!(err, HttpFetchError::InvalidConfig { .. }));
        assert!(err.to_string().contains("client_cert_path"), "got: {err}");
    }

    #[test]
    fn mtls_rejects_invalid_empty_missing_and_oversize_pem_without_leaking_bytes() {
        let dir = temp_test_dir("mtls-invalid");
        let cert_path = dir.join("client.crt");
        let key_path = dir.join("client.key");

        // Missing files -> InvalidConfig
        let cfg_missing = HttpFeedConfig::new("https://example.com/rt.pb", "rtr-test/1.0")
            .with_client_identity(&cert_path, &key_path);
        assert!(matches!(
            HttpConditionalFetcher::new(cfg_missing).unwrap_err(),
            HttpFetchError::InvalidConfig { .. }
        ));

        // Invalid PEM content -> ClientBuild without leaking canary bytes
        let canary = "SENSITIVE_KEY_CANARY_MUST_NOT_APPEAR_IN_ERROR";
        fs::write(&cert_path, "not a valid certificate\n").unwrap();
        fs::write(&key_path, format!("corrupt material {canary}\n")).unwrap();
        let cfg_bad = HttpFeedConfig::new("https://example.com/rt.pb", "rtr-test/1.0")
            .with_client_identity(&cert_path, &key_path);
        let err = HttpConditionalFetcher::new(cfg_bad).unwrap_err();
        assert!(matches!(err, HttpFetchError::ClientBuild(_)));
        let msg = err.to_string();
        assert!(
            !msg.contains(canary),
            "error message leaked PEM content: {msg}"
        );

        // Empty/whitespace file -> InvalidConfig
        fs::write(&cert_path, "   \n\t\n").unwrap();
        let cfg_empty = HttpFeedConfig::new("https://example.com/rt.pb", "rtr-test/1.0")
            .with_client_identity(&cert_path, &key_path);
        assert!(matches!(
            HttpConditionalFetcher::new(cfg_empty).unwrap_err(),
            HttpFetchError::InvalidConfig { .. }
        ));

        // Oversize file (> 1 MiB) -> InvalidConfig
        let oversize = vec![b'A'; MAX_CLIENT_PEM_BYTES + 1];
        fs::write(&cert_path, &oversize).unwrap();
        let cfg_big = HttpFeedConfig::new("https://example.com/rt.pb", "rtr-test/1.0")
            .with_client_identity(&cert_path, &key_path);
        let err_big = HttpConditionalFetcher::new(cfg_big).unwrap_err();
        assert!(matches!(err_big, HttpFetchError::InvalidConfig { .. }));
        assert!(err_big.to_string().contains("exceeds maximum size"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mtls_redirect_policy_rejects_cross_origin_redirects() {
        let primary = Url::parse("https://api.mobilithek.info/feed.pb").unwrap();
        let origin = primary.origin();

        // Same-origin redirect is permitted.
        let same = Url::parse("https://api.mobilithek.info/v2/feed.pb").unwrap();
        assert!(is_redirect_target_allowed(&same, true, &[], Some(&origin)).is_ok());

        // Different host, port, or scheme must be rejected when mTLS origin is pinned.
        let diff_host = Url::parse("https://other.example/feed.pb").unwrap();
        let diff_port = Url::parse("https://api.mobilithek.info:8443/feed.pb").unwrap();
        let diff_scheme = Url::parse("http://api.mobilithek.info/feed.pb").unwrap();
        assert!(is_redirect_target_allowed(&diff_host, true, &[], Some(&origin)).is_err());
        assert!(is_redirect_target_allowed(&diff_port, true, &[], Some(&origin)).is_err());
        assert!(is_redirect_target_allowed(&diff_scheme, true, &[], Some(&origin)).is_err());

        // Fallback client (same_origin = None) still allows cross-origin HTTPS,
        // while rejecting insecure non-loopback HTTP.
        assert!(is_redirect_target_allowed(&diff_host, true, &[], None).is_ok());
        assert!(is_redirect_target_allowed(&diff_scheme, true, &[], None).is_err());
    }

    #[test]
    fn host_scoped_insecure_http_allowlist_validates_and_matches_strictly() {
        // Empty by default.
        let default_cfg = HttpFeedConfig::new("http://has-a.name/siri.xml", "rtr-test/1.0");
        assert!(default_cfg.allow_insecure_http_hosts.is_empty());
        assert!(matches!(
            HttpConditionalFetcher::new(default_cfg).unwrap_err(),
            HttpFetchError::InsecureUrl { .. }
        ));

        // Explicit allowlist (mixed case) allows exact host, rejects other hosts.
        let allowed_cfg = HttpFeedConfig::new("http://has-a.name/siri.xml", "rtr-test/1.0")
            .with_allow_insecure_http_hosts(["HAS-A.NAME"]);
        assert!(HttpConditionalFetcher::new(allowed_cfg).is_ok());

        let other_host_cfg = HttpFeedConfig::new("http://other.example/siri.xml", "rtr-test/1.0")
            .with_allow_insecure_http_hosts(["has-a.name"]);
        assert!(matches!(
            HttpConditionalFetcher::new(other_host_cfg).unwrap_err(),
            HttpFetchError::InsecureUrl { .. }
        ));

        // Subdomain must NOT match bare host.
        let sub_cfg = HttpFeedConfig::new("http://sub.has-a.name/siri.xml", "rtr-test/1.0")
            .with_allow_insecure_http_hosts(["has-a.name"]);
        assert!(matches!(
            HttpConditionalFetcher::new(sub_cfg).unwrap_err(),
            HttpFetchError::InsecureUrl { .. }
        ));

        // Fallback URLs obey the exact same host-scoped allowlist.
        let bad_fb = HttpFeedConfig::new("http://has-a.name/siri.xml", "rtr-test/1.0")
            .with_allow_insecure_http_hosts(["has-a.name"])
            .with_fallback_urls(["http://unlisted.example/siri.xml"]);
        assert!(matches!(
            HttpConditionalFetcher::new(bad_fb).unwrap_err(),
            HttpFetchError::InsecureUrl { .. }
        ));

        // Bare IPv6 literal (plain and bracketed) works.
        let v6_plain = HttpFeedConfig::new("http://[2001:db8::1]/siri.xml", "rtr-test/1.0")
            .with_allow_insecure_http_hosts(["2001:db8::1"]);
        assert!(HttpConditionalFetcher::new(v6_plain).is_ok());
        let v6_bracket = HttpFeedConfig::new("http://[2001:db8::1]/siri.xml", "rtr-test/1.0")
            .with_allow_insecure_http_hosts(["[2001:db8::1]"]);
        assert!(HttpConditionalFetcher::new(v6_bracket).is_ok());

        // Reject wildcards, schemes, ports, paths, userinfo, and empty entries.
        for bad in [
            "",
            "   ",
            "*",
            "*.has-a.name",
            "http://has-a.name",
            "has-a.name:80",
            "has-a.name/path",
            "user@has-a.name",
            "has-a.name?a=1",
            "[2001:db8::1]:80",
            ".has-a.name",
            "has-a.name.",
        ] {
            let cfg = HttpFeedConfig::new("https://has-a.name/siri.xml", "rtr-test/1.0")
                .with_allow_insecure_http_hosts([bad]);
            assert!(
                matches!(
                    HttpConditionalFetcher::new(cfg).unwrap_err(),
                    HttpFetchError::InvalidConfig { .. }
                ),
                "expected InvalidConfig for allow_insecure_http_hosts entry {bad:?}"
            );
        }
    }

    #[tokio::test]
    async fn redirect_policy_enforces_host_scoped_insecure_http_allowlist() {
        let allowlist = parse_allowed_insecure_http_hosts(&["has-a.name".to_string()]).unwrap();
        let allowed_target = Url::parse("http://has-a.name/v2/siri.xml").unwrap();
        let disallowed_target = Url::parse("http://evil.example/siri.xml").unwrap();
        let sub_target = Url::parse("http://cdn.has-a.name/siri.xml").unwrap();
        assert!(is_redirect_target_allowed(&allowed_target, false, &allowlist, None).is_ok());
        assert!(is_redirect_target_allowed(&disallowed_target, false, &allowlist, None).is_err());
        assert!(is_redirect_target_allowed(&sub_target, false, &allowlist, None).is_err());

        // Even with allowlisted host, mTLS origin pinning still rejects scheme downgrade.
        let https_origin = Url::parse("https://has-a.name/siri.xml").unwrap().origin();
        assert!(
            is_redirect_target_allowed(&allowed_target, false, &allowlist, Some(&https_origin))
                .is_err()
        );

        // End-to-end redirect hop rejection over real TCP listener.
        let (url, _) = spawn_test_server(vec![ScriptedResponse {
            status_line: "302 Found",
            headers: vec![("Location", "http://unlisted.example/steal")],
            body: Vec::new(),
        }])
        .await;
        let cfg =
            HttpFeedConfig::new(url, "rtr-test/1.0").with_allow_insecure_http_hosts(["has-a.name"]);
        let mut fetcher = HttpConditionalFetcher::new(cfg).unwrap();
        let err = fetcher.fetch().await.unwrap_err();
        assert!(
            matches!(err, HttpFetchError::Request { .. }),
            "got: {err:?}"
        );
        assert!(!err.is_connectivity_or_ipv6_error());
    }

    #[tokio::test]
    async fn gzip_decompression_cap_works_independently_of_max_bytes() {
        let plain = vec![b'X'; 4096];
        let gz = gzip_bytes(&plain);
        assert!(gz.len() < 200, "fixture should compress well");

        let (url, _) = spawn_test_server(vec![
            // Large wire limit, tight decompressed limit -> must reject bomb.
            ScriptedResponse {
                status_line: "200 OK",
                headers: vec![("Content-Encoding", "gzip")],
                body: gz.clone(),
            },
            // Tight wire limit, sufficient decompressed limit -> must succeed.
            ScriptedResponse {
                status_line: "200 OK",
                headers: vec![("Content-Encoding", "gzip")],
                body: gz,
            },
        ])
        .await;

        let cfg_bomb = HttpFeedConfig::new(url.clone(), "rtr-test/1.0")
            .with_max_bytes(1024 * 1024)
            .with_max_decompressed_bytes(1024);
        let mut f1 = HttpConditionalFetcher::new(cfg_bomb).unwrap();
        let err = f1.fetch().await.unwrap_err();
        assert!(matches!(
            err,
            HttpFetchError::TooLarge {
                max_bytes: 1024,
                ..
            }
        ));

        let cfg_ok = HttpFeedConfig::new(url.clone(), "rtr-test/1.0")
            .with_max_bytes(512)
            .with_max_decompressed_bytes(8192);
        let mut f2 = HttpConditionalFetcher::new(cfg_ok).unwrap();
        match f2.fetch().await.unwrap() {
            HttpFetchOutcome::Body { bytes, .. } => assert_eq!(bytes.len(), 4096),
            other => panic!("expected Body, got {other:?}"),
        }

        let cfg_zero = HttpFeedConfig::new(url, "rtr-test/1.0").with_max_decompressed_bytes(0);
        assert!(matches!(
            HttpConditionalFetcher::new(cfg_zero).unwrap_err(),
            HttpFetchError::InvalidConfig { .. }
        ));
    }

    #[tokio::test]
    async fn per_feed_request_timeout_and_siri_defaults_honored() {
        const {
            assert!(DEFAULT_MAX_BYTES == 64 * 1024 * 1024);
            assert!(DEFAULT_SIRI_MAX_BYTES >= 96 * 1024 * 1024);
            assert!(DEFAULT_SIRI_REQUEST_TIMEOUT.as_secs() >= 45);
            assert!(DEFAULT_SIRI_MAX_DECOMPRESSED_BYTES == 32 * 1024 * 1024);
        }

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf).await;
                tokio::time::sleep(Duration::from_millis(400)).await;
                let _ = sock
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                    )
                    .await;
            }
        });

        let mut cfg = HttpFeedConfig::new(
            format!("http://127.0.0.1:{}/slow", addr.port()),
            "rtr-test/1.0",
        )
        .with_request_timeout(Duration::from_millis(80));
        cfg.max_retries = 0;
        let mut fetcher = HttpConditionalFetcher::new(cfg).unwrap();
        let err = fetcher.fetch().await.unwrap_err();
        assert!(matches!(err, HttpFetchError::Request { .. }));
        assert!(err.is_connectivity_or_ipv6_error());
    }

    #[test]
    fn connectivity_or_ipv6_error_classifier() {
        let v6 = HttpFetchError::Request {
            url: "http://has-a.name/siri".into(),
            reason:
                "error sending request: tcp connect error: Network is unreachable (os error 101)"
                    .into(),
        };
        let dns = HttpFetchError::Request {
            url: "http://has-a.name/siri".into(),
            reason: "dns error: failed to lookup address information".into(),
        };
        let policy = HttpFetchError::InsecureUrl {
            url: "http://example.com".into(),
        };
        let status = HttpFetchError::HttpStatus {
            url: "http://has-a.name/siri".into(),
            status: 404,
        };
        assert!(is_connectivity_or_ipv6_error(&v6));
        assert!(v6.is_connectivity_or_ipv6_error());
        assert!(is_connectivity_or_ipv6_error(&dns));
        assert!(!is_connectivity_or_ipv6_error(&policy));
        assert!(!is_connectivity_or_ipv6_error(&status));
    }
}
