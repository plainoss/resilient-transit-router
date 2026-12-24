//! Commercial-gated DB OpenBoards v1 polling loop (`#[cfg(feature = "control")]`).
//!
//! # License isolation invariant
//! - Credentials (`DB_OPENBOARDS_API_KEY`, `DB_OPENBOARDS_CLIENT_ID`) are read
//!   **strictly from environment variables** (no CLI flags, no fallback to
//!   `DB_API_KEY`/`DB_CLIENT_ID`, never echoed in logs or errors).
//! - Decoded overlays stay inside `GatedPayload<RtOverlay>` and are published
//!   exclusively via `state.world.publish_gated_overlay(...)`.
//! - **Zero** calls to `BronzeObserver`, `RtFrameObserver`, or any open archive.

#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use rtr_core::{FeedId, GatedPayload};
use rtr_ingest::{
    BoardDirection, HARD_CAP_BURST, HARD_CAP_REQ_PER_MIN, HealthCounters, MAX_LOOKAHEAD_MIN,
    OpenBoardsApiKey, OpenBoardsClient, OpenBoardsClientId, OpenBoardsConfig, OpenBoardsError,
    OpenBoardsFetchResult, OpenBoardsMetricsSnapshot, StationCrosswalk, TieredStopResolver,
    TripMatcher, decode_openboards_into_overlay,
};
use rtr_serve::{AppState, AuditEvent, RefreshOutcome};
use rtr_timetable::Timetable;

use crate::http_rt::redact_url_for_log;

const ENV_API_KEY: &str = "DB_OPENBOARDS_API_KEY";
const ENV_CLIENT_ID: &str = "DB_OPENBOARDS_CLIENT_ID";
/// Live-probed safe `boardConfigurations: ["NONE"]` batch size: `3` returned
/// `REGIONAL_TRAIN=32` (0 truncations), whereas `6` saturated `REGIONAL_TRAIN=50`
/// and `10` saturated both `HIGH_SPEED_TRAIN=50` and `REGIONAL_TRAIN=50`.
pub const DEFAULT_TIER2_BATCH_SIZE: usize = 3;
/// Headroom reserved above base Tier-1 + Tier-2 polling for adaptive `CITY_TRAIN`
/// splits at dense hubs (e.g. Berlin Ostbahnhof, München Hbf).
const ADAPTIVE_SPLIT_RESERVE_RPM: f64 = 4.0;
const DEFAULT_LOOKBACK_MIN: u32 = 5;

/// Deterministic request-rate budget estimate for an [`OpenBoardsRtSource`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpenBoardsRpmBudget {
    pub tier1_base_rpm: f64,
    pub configured_tier2_rpm: f64,
    pub effective_tier2_rpm: f64,
    pub headroom_rpm: f64,
    pub effective_tier2_poll: Duration,
    pub tier2_batches: usize,
    pub tier2_full_cycle_secs: u64,
    pub near_saturation: bool,
}

/// Estimates OpenBoards RPM usage and chooses the fastest safe Tier-2 poll
/// interval (`>= tier1_poll`, `<= tier2_poll`) that fits inside `max_rpm`
/// after reserving [`ADAPTIVE_SPLIT_RESERVE_RPM`] for adaptive `CITY_TRAIN` splits.
pub fn estimate_rpm_budget(
    tier1_count: usize,
    tier2_count: usize,
    tier1_poll: Duration,
    tier2_poll: Duration,
    tier2_batch_size: usize,
    max_rpm: u32,
) -> OpenBoardsRpmBudget {
    let t1_poll = tier1_poll.max(Duration::from_secs(1));
    let t2_poll = tier2_poll.max(Duration::from_secs(1));
    let batch = tier2_batch_size.max(1);
    let max_f = f64::from(max_rpm.max(1));

    // Each hub/batch polls both departures and arrivals (2 POSTs).
    let tier1_base_rpm = (tier1_count as f64) * 2.0 * 60.0 / t1_poll.as_secs_f64();
    let configured_tier2_rpm = if tier2_count == 0 {
        0.0
    } else {
        2.0 * 60.0 / t2_poll.as_secs_f64()
    };

    let avail_for_tier2 = (max_f - tier1_base_rpm - ADAPTIVE_SPLIT_RESERVE_RPM).max(0.0);
    let effective_tier2_poll = if tier2_count == 0 || t2_poll <= t1_poll {
        t2_poll
    } else {
        // Accelerate Tier-2 strictly when RPM headroom covers it without eating
        // into the adaptive split reserve.
        let min_safe_secs = if avail_for_tier2 > 0.0 {
            (2.0 * 60.0 / avail_for_tier2).ceil()
        } else {
            t2_poll.as_secs_f64()
        };
        let target_secs = min_safe_secs
            .max(t1_poll.as_secs_f64())
            .min(t2_poll.as_secs_f64());
        Duration::from_secs_f64(target_secs)
    };

    let effective_tier2_rpm = if tier2_count == 0 {
        0.0
    } else {
        2.0 * 60.0 / effective_tier2_poll.as_secs_f64()
    };
    let headroom_rpm = max_f - (tier1_base_rpm + effective_tier2_rpm);
    let tier2_batches = tier2_count.div_ceil(batch);
    let tier2_full_cycle_secs =
        (tier2_batches as u64).saturating_mul(effective_tier2_poll.as_secs());
    let near_saturation = (tier1_base_rpm + effective_tier2_rpm) > max_f * 0.85;

    OpenBoardsRpmBudget {
        tier1_base_rpm,
        configured_tier2_rpm,
        effective_tier2_rpm,
        headroom_rpm,
        effective_tier2_poll,
        tier2_batches,
        tier2_full_cycle_secs,
        near_saturation,
    }
}

/// Secret-redacting DB OpenBoards credentials loaded strictly from env vars.
#[derive(Clone)]
pub struct OpenBoardsCredentials {
    api_key: OpenBoardsApiKey,
    client_id: OpenBoardsClientId,
}

impl std::fmt::Debug for OpenBoardsCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenBoardsCredentials")
            .field("api_key", &self.api_key)
            .field("client_id", &self.client_id)
            .finish()
    }
}

impl OpenBoardsCredentials {
    /// Reads `DB_OPENBOARDS_API_KEY` and `DB_OPENBOARDS_CLIENT_ID` strictly from
    /// process environment variables. Never falls back to `DB_API_KEY` or
    /// `DB_CLIENT_ID` and never echoes credential values.
    pub fn from_env() -> Result<Self, String> {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    pub fn from_lookup<F>(lookup: F) -> Result<Self, String>
    where
        F: Fn(&str) -> Option<String>,
    {
        let api_key = lookup(ENV_API_KEY)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                format!(
                    "--openboards-enabled requires non-empty environment variable {ENV_API_KEY} (no fallback to DB_API_KEY)"
                )
            })?;
        let client_id = lookup(ENV_CLIENT_ID)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                format!(
                    "--openboards-enabled requires non-empty environment variable {ENV_CLIENT_ID} (no fallback to DB_CLIENT_ID)"
                )
            })?;
        Ok(Self {
            api_key: OpenBoardsApiKey::new(api_key),
            client_id: OpenBoardsClientId::new(client_id),
        })
    }
}

/// Runtime configuration for [`OpenBoardsRtSource`].
#[derive(Debug, Clone)]
pub struct OpenBoardsRtConfig {
    pub base_url: String,
    pub stations_file: PathBuf,
    pub stations_csv_file: Option<PathBuf>,
    pub feed_id: String,
    pub max_rpm: u32,
    pub burst: u32,
    pub lookahead_min: u32,
    pub tier1_poll: Duration,
    pub tier2_poll: Duration,
    pub tier2_batch_size: usize,
    pub allow_http_loopback: bool,
}

impl OpenBoardsRtConfig {
    pub fn clamped_max_rpm(&self) -> u32 {
        self.max_rpm.clamp(5, HARD_CAP_REQ_PER_MIN)
    }

    pub fn clamped_burst(&self) -> u32 {
        self.burst.clamp(1, HARD_CAP_BURST)
    }

    pub fn clamped_lookahead_min(&self) -> u32 {
        self.lookahead_min.clamp(1, MAX_LOOKAHEAD_MIN)
    }
}

struct OpenBoardsRtInner {
    client: OpenBoardsClient,
    rt: Option<tokio::runtime::Runtime>,
    crosswalk: StationCrosswalk,
    cached_epoch: Option<u64>,
    resolver: Option<TieredStopResolver>,
    matcher: Option<TripMatcher>,
    tier1_evas: Vec<String>,
    tier2_evas: Vec<String>,
    tier2_cursor: usize,
    last_tier2_poll: Option<Instant>,
    prev_client_metrics: OpenBoardsMetricsSnapshot,
    lane_health: Option<HealthCounters>,
}

impl Drop for OpenBoardsRtInner {
    fn drop(&mut self) {
        if let Some(rt) = self.rt.take() {
            rt.shutdown_background();
        }
    }
}

/// Dedicated current-thread Tokio OpenBoards poller feeding `World`'s
/// commercial-gated overlay lane exclusively.
pub struct OpenBoardsRtSource {
    feed_id: String,
    redacted_base_url: String,
    tier1_poll: Duration,
    tier2_poll: Duration,
    tier2_batch_size: usize,
    inner: Mutex<OpenBoardsRtInner>,
}

impl std::fmt::Debug for OpenBoardsRtSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenBoardsRtSource")
            .field("feed_id", &self.feed_id)
            .field("base_url", &self.redacted_base_url)
            .finish_non_exhaustive()
    }
}

impl OpenBoardsRtSource {
    pub fn new(cfg: OpenBoardsRtConfig, creds: OpenBoardsCredentials) -> Result<Self, String> {
        let mut crosswalk = StationCrosswalk::load_hubs_json_file(&cfg.stations_file)
            .map_err(|e| format!("failed to load OpenBoards stations catalog: {e}"))?;
        if let Some(csv_path) = cfg.stations_csv_file.as_deref() {
            if csv_path.is_file() {
                match crosswalk.load_stations_csv_db_id(csv_path) {
                    Ok(loaded) => {
                        tracing::info!(
                            path = %csv_path.display(),
                            loaded_stations = loaded,
                            "loaded stations.csv (db_id join) into OpenBoards crosswalk"
                        );
                    }
                    Err(e) => {
                        tracing::warn!(
                            path = %csv_path.display(),
                            error = %e,
                            "failed to load stations.csv into OpenBoards crosswalk; continuing with hubs catalog"
                        );
                    }
                }
            } else {
                tracing::debug!(
                    path = %csv_path.display(),
                    "optional stations.csv not present for OpenBoards crosswalk"
                );
            }
        }
        let tier1_evas: Vec<String> = crosswalk
            .tier_hubs(1)
            .into_iter()
            .map(|h| h.eva.clone())
            .collect();
        let tier2_evas: Vec<String> = crosswalk
            .tier_hubs(2)
            .into_iter()
            .map(|h| h.eva.clone())
            .collect();
        if tier1_evas.is_empty() && tier2_evas.is_empty() {
            return Err("OpenBoards stations catalog contains zero hubs".to_string());
        }

        let redacted_base_url = redact_url_for_log(&cfg.base_url);
        let mut ob_cfg = OpenBoardsConfig::new(creds.api_key, creds.client_id);
        ob_cfg.base_url = cfg.base_url.trim().to_string();
        ob_cfg.max_req_per_min = cfg.clamped_max_rpm();
        ob_cfg.max_burst = cfg.clamped_burst();
        ob_cfg.lookback_min = DEFAULT_LOOKBACK_MIN;
        ob_cfg.lookahead_min = cfg.clamped_lookahead_min();
        ob_cfg.allow_http_loopback = cfg.allow_http_loopback;

        let max_rpm = ob_cfg.max_req_per_min;
        let client = OpenBoardsClient::new(ob_cfg).map_err(|e| e.to_string())?;
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .enable_time()
            .build()
            .map_err(|e| format!("failed to build OpenBoards RT runtime: {e}"))?;

        let tier1_poll = cfg.tier1_poll.max(Duration::from_secs(1));
        let configured_tier2_poll = cfg.tier2_poll.max(Duration::from_secs(1));
        let tier2_batch_size = cfg.tier2_batch_size.max(1);
        let budget = estimate_rpm_budget(
            tier1_evas.len(),
            tier2_evas.len(),
            tier1_poll,
            configured_tier2_poll,
            tier2_batch_size,
            max_rpm,
        );
        if budget.near_saturation {
            tracing::warn!(
                feed_id = %cfg.feed_id,
                tier1_hubs = tier1_evas.len(),
                tier2_hubs = tier2_evas.len(),
                max_rpm,
                tier1_base_rpm = format_args!("{:.1}", budget.tier1_base_rpm),
                tier2_rpm = format_args!("{:.1}", budget.effective_tier2_rpm),
                headroom_rpm = format_args!("{:.1}", budget.headroom_rpm),
                tier1_poll_secs = tier1_poll.as_secs(),
                tier2_poll_secs = budget.effective_tier2_poll.as_secs(),
                tier2_full_cycle_min = format_args!("{:.1}", budget.tier2_full_cycle_secs as f64 / 60.0),
                "OpenBoards RPM budget near saturation; Tier-2 hubs rotate slowly unless tier1_poll or max_rpm is raised"
            );
        } else {
            tracing::info!(
                feed_id = %cfg.feed_id,
                tier1_hubs = tier1_evas.len(),
                tier2_hubs = tier2_evas.len(),
                max_rpm,
                tier1_base_rpm = format_args!("{:.1}", budget.tier1_base_rpm),
                tier2_rpm = format_args!("{:.1}", budget.effective_tier2_rpm),
                headroom_rpm = format_args!("{:.1}", budget.headroom_rpm),
                tier1_poll_secs = tier1_poll.as_secs(),
                tier2_poll_secs = budget.effective_tier2_poll.as_secs(),
                tier2_full_cycle_min = format_args!("{:.1}", budget.tier2_full_cycle_secs as f64 / 60.0),
                "OpenBoards RPM budget configured"
            );
        }

        Ok(Self {
            feed_id: cfg.feed_id,
            redacted_base_url,
            tier1_poll,
            tier2_poll: budget.effective_tier2_poll,
            tier2_batch_size,
            inner: Mutex::new(OpenBoardsRtInner {
                client,
                rt: Some(rt),
                crosswalk,
                cached_epoch: None,
                resolver: None,
                matcher: None,
                tier1_evas,
                tier2_evas,
                tier2_cursor: 0,
                last_tier2_poll: None,
                prev_client_metrics: OpenBoardsMetricsSnapshot::default(),
                lane_health: None,
            }),
        })
    }

    pub fn feed_id(&self) -> &str {
        &self.feed_id
    }

    pub fn redacted_base_url(&self) -> &str {
        &self.redacted_base_url
    }

    pub fn tier1_poll(&self) -> Duration {
        self.tier1_poll
    }

    pub fn hub_counts(&self) -> (usize, usize) {
        let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        (guard.tier1_evas.len(), guard.tier2_evas.len())
    }

    /// Executes one blocking sweep (Tier 1 `DIRECT` 1 EVA/POST + optional
    /// round-robin Tier 2 `NONE` batch), updates `World` observability counters,
    /// and publishes strictly via `state.world.publish_gated_overlay(...)`.
    pub fn poll_once_blocking(&self, state: &AppState) -> Result<Option<RefreshOutcome>, String> {
        let epoch = state.world.epoch();
        if epoch & 1 == 1 {
            return Err("timetable swap in flight".to_string());
        }
        let tt = state
            .world
            .timetable()
            .ok_or_else(|| "timetable not loaded".to_string())?;
        let now = state.now();
        let started = Instant::now();

        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let inner = &mut *guard;
        if inner.rt.is_none() {
            return Err("OpenBoards RT runtime already shut down".to_string());
        }

        let mut batches: Vec<GatedPayload<OpenBoardsFetchResult>> = Vec::new();
        let mut last_err: Option<String> = None;
        let mut circuit_tripped = false;

        let maybe_poll_tier2 = |inner: &mut OpenBoardsRtInner,
                                batches: &mut Vec<GatedPayload<OpenBoardsFetchResult>>,
                                last_err: &mut Option<String>,
                                circuit_tripped: &mut bool| {
            let tier2_due = !*circuit_tripped
                && !inner.tier2_evas.is_empty()
                && inner
                    .last_tier2_poll
                    .is_none_or(|prev| prev.elapsed() >= self.tier2_poll);
            if !tier2_due {
                return;
            }
            let Some(runtime) = inner.rt.as_ref() else {
                return;
            };
            let prev_cursor = inner.tier2_cursor;
            let batch_evas = next_round_robin_batch(
                &inner.tier2_evas,
                &mut inner.tier2_cursor,
                self.tier2_batch_size,
            );
            let eva_refs: Vec<&str> = batch_evas.iter().map(String::as_str).collect();
            let mut made_attempt = false;
            for dir in [BoardDirection::Departure, BoardDirection::Arrival] {
                match runtime.block_on(inner.client.fetch_tier2_batch_none(dir, &eva_refs, now)) {
                    Ok(res) => {
                        made_attempt = true;
                        batches.push(res);
                    }
                    Err(OpenBoardsError::CircuitOpen { retry_after }) => {
                        *circuit_tripped = true;
                        *last_err = Some(format!(
                            "OpenBoards circuit breaker open (retry after {}s)",
                            retry_after.as_secs()
                        ));
                        break;
                    }
                    Err(OpenBoardsError::Unauthorized { status }) => {
                        *circuit_tripped = true;
                        *last_err = Some(format!("OpenBoards auth rejected (HTTP {status})"));
                        break;
                    }
                    Err(err) => {
                        made_attempt = true;
                        tracing::warn!(
                            feed_id = %self.feed_id,
                            direction = ?dir,
                            error = %err,
                            "OpenBoards Tier-2 batch poll failed"
                        );
                        if last_err.is_none() {
                            *last_err = Some(err.to_string());
                        }
                    }
                }
            }
            if made_attempt {
                inner.last_tier2_poll = Some(Instant::now());
            } else {
                // Immediate CircuitOpen/Unauthorized before any request hit the network:
                // keep the cursor and poll timestamp so this batch retries once recovered.
                inner.tier2_cursor = prev_cursor;
            }
        };

        // Tier 1: strictly 1 EVA per POST with `boardConfigurations: ["DIRECT"]`.
        // Interleave due Tier-2 round-robin batches between Tier-1 hubs so Tier-2
        // freshness is decoupled from the full Tier-1 sweep duration.
        let tier1_evas = inner.tier1_evas.clone();
        for eva in &tier1_evas {
            maybe_poll_tier2(inner, &mut batches, &mut last_err, &mut circuit_tripped);
            if circuit_tripped {
                break;
            }
            let Some(runtime) = inner.rt.as_ref() else {
                break;
            };
            match runtime.block_on(inner.client.fetch_hub_direct_pair(eva, now)) {
                Ok(mut pair) => batches.append(&mut pair),
                Err(OpenBoardsError::CircuitOpen { retry_after }) => {
                    circuit_tripped = true;
                    last_err = Some(format!(
                        "OpenBoards circuit breaker open (retry after {}s)",
                        retry_after.as_secs()
                    ));
                    break;
                }
                Err(OpenBoardsError::Unauthorized { status }) => {
                    circuit_tripped = true;
                    last_err = Some(format!("OpenBoards auth rejected (HTTP {status})"));
                    break;
                }
                Err(err) => {
                    tracing::warn!(
                        feed_id = %self.feed_id,
                        eva = %eva,
                        error = %err,
                        "OpenBoards Tier-1 hub poll failed"
                    );
                    last_err = Some(err.to_string());
                }
            }
        }
        // Ensure Tier 2 still polls when Tier 1 is empty or came due on the final hub.
        maybe_poll_tier2(inner, &mut batches, &mut last_err, &mut circuit_tripped);

        // Sync client-side telemetry deltas into World observability counters.
        let next_metrics = inner.client.metrics_snapshot();
        sync_client_metrics(state, &mut inner.prev_client_metrics, next_metrics);

        if batches.is_empty() {
            return match last_err {
                Some(msg) => Err(msg),
                None => Ok(None),
            };
        }

        // Rebuild epoch-scoped resolver & matcher whenever Timetable epoch changes.
        rebuild_indexes_if_needed(inner, epoch, &tt);
        let Some(resolver) = inner.resolver.as_ref() else {
            return Err("OpenBoards stop resolver unavailable".to_string());
        };
        let Some(matcher) = inner.matcher.as_ref() else {
            return Err("OpenBoards trip matcher unavailable".to_string());
        };

        let feed_id = FeedId::new(&self.feed_id).map_err(|e| e.to_string())?;
        // Maintain strictly lane-local HealthCounters so sibling open feeds are
        // never copied into `lanes.gated` and cannot resurrect cleared lanes.
        let health = inner
            .lane_health
            .get_or_insert_with(|| HealthCounters::new(state.config.rt_freeze_threshold_sec));
        let prev_hash = health
            .feed_state(&feed_id)
            .map(|s| s.last_payload_sha256.clone());
        if let Some(today) = rtr_serve::berlin_date(now) {
            health.reset_daily_counters_if_new_day(&today.format("%Y-%m-%d").to_string());
        }
        let tentative_gen = state.world.current_overlay_generation().saturating_add(1);

        let gated_decoded = decode_openboards_into_overlay(
            &batches,
            feed_id,
            now,
            &tt,
            &mut inner.crosswalk,
            resolver,
            matcher,
            health,
            tentative_gen,
        );
        let health_snapshot = health.clone();
        // Drop borrow on guard fields before locking/releasing.
        let stats = gated_decoded.inner().stats;
        let canonical_sha = gated_decoded.inner().canonical_sha256.clone();
        let changed = prev_hash.as_deref() != Some(canonical_sha.as_str());
        let entity_count = stats.deduped_entries;
        let matched_trips = stats.matched_trips;
        let cancels = stats.trip_cancels.saturating_add(stats.stop_skips);
        let poll_duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        // Keep payload strictly inside GatedPayload boundary.
        let gated_overlay =
            GatedPayload::new_commercial_gated(gated_decoded.inner().overlay.clone());

        let ob_stats = rtr_serve::OpenBoardsPublishStats {
            matched_trips,
            platform_swaps: stats.platform_swaps,
            cancels,
            poll_duration_ms,
            last_success_ts: now.get(),
        };
        let Some(generation) = state.world.publish_gated_overlay_with_stats(
            epoch,
            gated_overlay,
            health_snapshot,
            changed,
            Some(ob_stats),
        ) else {
            return Err("discarded: timetable reloaded during OpenBoards decode".to_string());
        };
        if changed {
            state.notify_world_updated();
        }
        Ok(Some(RefreshOutcome {
            changed,
            entity_count,
            matched_trips,
            overlay_generation: generation,
        }))
    }
}

fn next_round_robin_batch(evas: &[String], cursor: &mut usize, batch_size: usize) -> Vec<String> {
    let n = evas.len();
    if n == 0 {
        return Vec::new();
    }
    let take = batch_size.min(n);
    let mut out = Vec::with_capacity(take);
    for _ in 0..take {
        let idx = *cursor % n;
        if let Some(eva) = evas.get(idx) {
            out.push(eva.clone());
        }
        *cursor = (*cursor).wrapping_add(1) % n;
    }
    out
}

fn rebuild_indexes_if_needed(inner: &mut OpenBoardsRtInner, epoch: u64, tt: &Timetable) {
    if inner.cached_epoch == Some(epoch) && inner.resolver.is_some() && inner.matcher.is_some() {
        return;
    }
    inner.resolver = Some(TieredStopResolver::build(tt, &inner.crosswalk));
    inner.matcher = Some(TripMatcher::build(tt));
    inner.cached_epoch = Some(epoch);
}

fn sync_client_metrics(
    state: &AppState,
    prev: &mut OpenBoardsMetricsSnapshot,
    next: OpenBoardsMetricsSnapshot,
) {
    for _ in 0..next.requests_total.saturating_sub(prev.requests_total) {
        state.world.record_openboards_request();
    }
    for _ in 0..next.errors_total.saturating_sub(prev.errors_total) {
        state.world.record_openboards_error();
    }
    for _ in 0..next
        .rate_limited_429_total
        .saturating_sub(prev.rate_limited_429_total)
    {
        state.world.record_openboards_429();
    }
    for _ in 0..next
        .truncations_total
        .saturating_sub(prev.truncations_total)
    {
        state.world.record_openboards_truncation();
    }
    state.world.set_openboards_circuit_open(next.circuit_open);
    *prev = next;
}

/// Runs one OpenBoards sweep on `spawn_blocking` and records audit events.
/// Never invokes any open archive observer (`BronzeObserver`).
pub async fn refresh_openboards_once(
    state: &Arc<AppState>,
    source: &Arc<OpenBoardsRtSource>,
) -> Result<Option<RefreshOutcome>, String> {
    let st = Arc::clone(state);
    let src = Arc::clone(source);
    let result = tokio::task::spawn_blocking(move || src.poll_once_blocking(&st))
        .await
        .map_err(|e| format!("openboards task failed: {e}"))
        .and_then(|r| r);
    match &result {
        Ok(Some(o)) => {
            state.audit.emit(AuditEvent::RefreshApplied {
                changed: o.changed,
                entity_count: o.entity_count,
                matched_trips: o.matched_trips,
                overlay_generation: o.overlay_generation,
            });
        }
        Ok(None) => {}
        Err(reason) => {
            state.audit.emit(AuditEvent::RefreshFailed {
                reason: reason.clone(),
            });
        }
    }
    result
}

/// Background polling loop for DB OpenBoards v1.
pub async fn run_openboards_refresh_loop(state: Arc<AppState>, source: Arc<OpenBoardsRtSource>) {
    let mut interval = tokio::time::interval(source.tier1_poll().max(Duration::from_secs(1)));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        interval.tick().await;
        if let Err(reason) = refresh_openboards_once(&state, &source).await {
            tracing::warn!(
                feed_id = %source.feed_id(),
                base_url = %source.redacted_base_url(),
                %reason,
                "OpenBoards RT refresh failed"
            );
        }
    }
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
    use chrono::NaiveDate;
    use rtr_core::{
        Clock, ClusterEpoch, EpochSec, LevelTag, OpenLicense, RouteId, SchedEpoch, StopId, TripId,
        TzId,
    };
    use rtr_ingest::{BoardConfiguration, LiveRtAdapter, OpenBoardsAdapter};
    use rtr_serve::{AuditBus, ServeConfig};
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
    };
    use std::io::{BufRead, BufReader, Read as _, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicI64, Ordering};

    struct FixedClock(AtomicI64);

    impl Clock for FixedClock {
        fn now_epoch_sec(&self) -> EpochSec {
            EpochSec::new(self.0.load(Ordering::SeqCst))
        }
    }

    #[test]
    fn credentials_strict_env_no_fallback_no_secret_echo() {
        let secret = "super-secret-token-xyz";
        let err = OpenBoardsCredentials::from_lookup(|name| match name {
            "DB_API_KEY" | "DB_CLIENT_ID" => Some(secret.to_string()),
            _ => None,
        })
        .unwrap_err();
        assert!(err.contains(ENV_API_KEY), "got: {err}");
        assert!(!err.contains(secret), "secret leaked in error: {err}");

        let err2 = OpenBoardsCredentials::from_lookup(|name| match name {
            ENV_API_KEY => Some(secret.to_string()),
            ENV_CLIENT_ID => Some("   ".to_string()),
            _ => None,
        })
        .unwrap_err();
        assert!(err2.contains(ENV_CLIENT_ID), "got: {err2}");
        assert!(!err2.contains(secret), "secret leaked in error: {err2}");

        let ok = OpenBoardsCredentials::from_lookup(|name| match name {
            ENV_API_KEY => Some(secret.to_string()),
            ENV_CLIENT_ID => Some("cid-123".to_string()),
            _ => None,
        })
        .unwrap();
        let dbg = format!("{ok:?}");
        assert!(!dbg.contains(secret));
        assert!(!dbg.contains("cid-123"));
        assert!(dbg.contains("<redacted>"));
    }

    #[test]
    fn round_robin_batch_wraps_fairly() {
        let evas = vec!["1".into(), "2".into(), "3".into(), "4".into()];
        let mut cur = 0;
        assert_eq!(
            next_round_robin_batch(&evas, &mut cur, 3),
            vec!["1", "2", "3"]
        );
        assert_eq!(
            next_round_robin_batch(&evas, &mut cur, 3),
            vec!["4", "1", "2"]
        );
        assert_eq!(
            next_round_robin_batch(&evas, &mut cur, 3),
            vec!["3", "4", "1"]
        );
    }

    #[tokio::test]
    async fn poll_publishes_gated_overlay_only_and_leaves_open_overlay_clean() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut content_len = 0usize;
                let mut is_dep = false;
                let mut first = true;
                loop {
                    let mut line = String::new();
                    let n = reader.read_line(&mut line).unwrap();
                    if first {
                        is_dep = line.contains("/departures");
                        first = false;
                    }
                    if n == 0 || line == "\r\n" || line == "\n" {
                        break;
                    }
                    if let Some(val) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        content_len = val.trim().parse().unwrap_or(0);
                    }
                }
                let mut req_body = vec![0u8; content_len];
                if content_len > 0 {
                    let _ = reader.read_exact(&mut req_body);
                }
                let body = if is_dep {
                    r#"{"departures":[{"journeyId":"j1","evaNumber":"8000105","time":"2026-12-23T12:05:00Z","timeSchedule":"2026-12-23T12:00:00Z","timeType":"REAL","transport":{"category":"ICE","journeyNumber":41,"type":"HIGH_SPEED_TRAIN"},"platform":{"name":"7"},"platformSchedule":{"name":"6"}}],"stopPlaces":[{"evaNumber":"8000105","ifopt":"de:06412:10","localizedNames":[{"name":"Frankfurt(Main)Hbf"}]}]}"#
                } else {
                    r#"{"arrivals":[],"stopPlaces":[]}"#
                };
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(body.as_bytes());
                let _ = stream.flush();
            }
        });

        let ts = chrono::NaiveDate::from_ymd_opt(2026, 12, 23)
            .unwrap()
            .and_hms_opt(12, 0, 0)
            .unwrap()
            .and_utc()
            .timestamp();
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let fv = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("S1").unwrap(),
                name: "Frankfurt(Main)Hbf".into(),
                lat: 50.107,
                lon: 8.663,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("6".into()),
                global_ref: Some("de:06412:10:0:6".into()),
            })
            .unwrap();
        let s2 = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("S2").unwrap(),
                name: "München Hbf".into(),
                lat: 48.140,
                lon: 11.558,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("11".into()),
                global_ref: Some("de:09162:6:0:11".into()),
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed: fv,
                id: RouteId::new("R1").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "ICE 41".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();
        b.add_trip(RawTrip {
            feed: fv,
            line_key: line,
            id: TripId::new("T1").unwrap(),
            service_date: d,
            short_name: "ICE 41".into(),
            headsign: "München".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(ts),
                        dep: SchedEpoch::from_utc(ts),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s2,
                    StopTime {
                        arr: SchedEpoch::from_utc(ts + 3600),
                        dep: SchedEpoch::from_utc(ts + 3600),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = Arc::new(b.build().unwrap());

        let tmp = std::env::temp_dir().join(format!(
            "rtr_ob_rt_test_{}_{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(
            &tmp,
            r#"{"hubs":[{"eva":"8000105","name":"Frankfurt(Main)Hbf","lat":50.107,"lon":8.663,"tier":1,"hub_key":"frankfurt_hbf","ifopt_prefix":"de:06412:10"}]}"#,
        )
        .unwrap();

        let clock: Arc<dyn Clock> = Arc::new(FixedClock(AtomicI64::new(ts)));
        let (audit, audit_task) = AuditBus::spawn(16, Arc::clone(&clock), None);
        let cfg = ServeConfig {
            rt_openboards_enabled: true,
            allow_no_forecast: true,
            ..ServeConfig::default()
        };
        let state = AppState::new(cfg, clock, audit, None).unwrap();
        state.world.set_rt_openboards_enabled(true);
        state.world.install_timetable(tt);

        let creds = OpenBoardsCredentials::from_lookup(|name| match name {
            ENV_API_KEY => Some("k".into()),
            ENV_CLIENT_ID => Some("c".into()),
            _ => None,
        })
        .unwrap();
        let src = OpenBoardsRtSource::new(
            OpenBoardsRtConfig {
                base_url: format!("http://{addr}/open-boards/v1"),
                stations_file: tmp.clone(),
                stations_csv_file: None,
                feed_id: "openboards".into(),
                max_rpm: 40,
                burst: 5,
                lookahead_min: 45,
                tier1_poll: Duration::from_secs(75),
                tier2_poll: Duration::from_secs(240),
                tier2_batch_size: 3,
                allow_http_loopback: true,
            },
            creds,
        )
        .unwrap();

        let st = Arc::clone(&state);
        let outcome = tokio::task::spawn_blocking(move || {
            let out = src.poll_once_blocking(&st);
            drop(src);
            out
        })
        .await
        .unwrap()
        .unwrap()
        .expect("outcome");
        assert_eq!(outcome.matched_trips, 1);
        assert!(state.world.rt_commercial_gated_active());
        assert!(state.world.overlay().contains_commercial_gated());
        assert!(
            !state.world.open_overlay().contains_commercial_gated(),
            "open_overlay must NEVER contain commercial_gated data"
        );
        let obs = state.world.rt_sources_snapshot();
        assert_eq!(obs.openboards_requests, 2);
        assert_eq!(obs.openboards_matched_trips, 1);
        assert_eq!(obs.openboards_platform_swaps, 1);
        assert!(!obs.openboards_circuit_open);

        server.join().unwrap();
        let _ = std::fs::remove_file(&tmp);
        drop(state);
        audit_task.abort();
        let _ = audit_task.await;
    }

    #[tokio::test]
    async fn openboards_ifopt_coupling_and_vehicle_seq_stay_gated_and_never_leak_to_open_overlay() {
        let ts = chrono::NaiveDate::from_ymd_opt(2026, 12, 23)
            .unwrap()
            .and_hms_opt(12, 0, 0)
            .unwrap()
            .and_utc()
            .timestamp();
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let fv = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("S1").unwrap(),
                name: "Frankfurt(Main)Hbf".into(),
                lat: 50.107,
                lon: 8.663,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("6".into()),
                global_ref: Some("de:06412:10:0:6".into()),
            })
            .unwrap();
        let s2 = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("S2").unwrap(),
                name: "Mannheim Hbf".into(),
                lat: 49.4793,
                lon: 8.4689,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("4".into()),
                global_ref: Some("de:08222:2417:0:4".into()),
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed: fv,
                id: RouteId::new("R1").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "RE 14".into(),
                long_name: String::new(),
                route_type: 106,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();
        let t_id = TripId::new("T_RE14A").unwrap();
        b.add_trip(RawTrip {
            feed: fv,
            line_key: line,
            id: t_id.clone(),
            service_date: d,
            short_name: "17699".into(),
            headsign: "Mannheim".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(ts),
                        dep: SchedEpoch::from_utc(ts),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s2,
                    StopTime {
                        arr: SchedEpoch::from_utc(ts + 3600),
                        dep: SchedEpoch::from_utc(ts + 3600),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = Arc::new(b.build().unwrap());
        let tidx = tt.trip_idx(&t_id, d).unwrap();

        let raw_json = br#"{
            "departures":[{
                "journeyId":"j1",
                "evaNumber":"8000105",
                "time":"2026-12-23T12:03:00Z",
                "timeSchedule":"2026-12-23T12:00:00Z",
                "timeType":"REAL",
                "transport":{"category":"RE","journeyNumber":17699,"line":{"name":"RE 14"},"type":"REGIONAL_TRAIN"},
                "platform":{"name":"7","ifopt":"de:06412:10:0:7"},
                "platformSchedule":{"name":"6","ifopt":"de:06412:10:0:6"},
                "vehicleSequenceAvailable":true,
                "travelsWith":[{
                    "journeyID":"j2",
                    "category":"RE",
                    "journeyNumber":17697,
                    "line":{"name":"RE 14"},
                    "destination":{"evaNumber":"8000244","name":"Mannheim Hbf"},
                    "separationAt":{"evaNumber":"8000244","name":"Mannheim Hbf"}
                }]
            }],
            "stopPlaces":[{"evaNumber":"8000105","ifopt":"de:06412:10","localizedNames":[{"name":"Frankfurt(Main)Hbf"}]}]
        }"#;

        let mut crosswalk = StationCrosswalk::default();
        let resolver = TieredStopResolver::build(&tt, &crosswalk);
        let matcher = TripMatcher::build(&tt);
        let mut health = HealthCounters::new(900);
        let adapter = OpenBoardsAdapter::new(
            FeedId::new("openboards").unwrap(),
            BoardDirection::Departure,
            vec!["8000105".to_string()],
            BoardConfiguration::Direct,
        );
        assert!(adapter.is_commercial_gated());
        let licensed = adapter
            .decode_bytes_into_overlay(
                raw_json,
                EpochSec::new(ts),
                &tt,
                &mut crosswalk,
                &resolver,
                &matcher,
                &mut health,
                1,
            )
            .unwrap();
        let gated_payload = match licensed {
            rtr_ingest::LicensedRtOverlay::Gated(g) => g,
            rtr_ingest::LicensedRtOverlay::Open(_) => panic!("must be commercial_gated"),
        };

        let clock: Arc<dyn Clock> = Arc::new(FixedClock(AtomicI64::new(ts)));
        let (audit, audit_task) = AuditBus::spawn(16, Arc::clone(&clock), None);
        let state = AppState::new(
            ServeConfig {
                rt_openboards_enabled: true,
                allow_no_forecast: true,
                ..ServeConfig::default()
            },
            clock,
            audit,
            None,
        )
        .unwrap();
        state.world.install_timetable(tt);
        let epoch = state.world.epoch();
        assert!(
            state
                .world
                .publish_gated_overlay(epoch, gated_payload, health)
        );

        let served = state.world.overlay();
        assert!(served.contains_commercial_gated());
        assert_eq!(
            served.live_platform_ifopt_at(tidx, 0),
            Some("de:06412:10:0:7")
        );
        let tr = served.trip_rt(tidx).unwrap();
        assert_eq!(tr.vehicle_sequence_available, Some(true));
        assert_eq!(tr.coupling_hints.len(), 1);
        assert_eq!(
            tr.coupling_hints[0].kind,
            rtr_timetable::rt_overlay::RtCouplingKind::TravelsWith
        );

        // Open overlay (used by ML/WAL/Bronze) MUST remain completely clean.
        let open = state.world.open_overlay();
        assert!(!open.contains_commercial_gated());
        assert!(open.trips.is_empty());
        assert_eq!(open.live_platform_ifopt_at(tidx, 0), None);

        drop(state);
        audit_task.abort();
        let _ = audit_task.await;
    }

    #[test]
    fn rpm_budget_accelerates_tier2_only_when_headroom_permits() {
        // Default hubs (25 Tier-1, 38 Tier-2, 90s/240s, max_rpm=40):
        // tier1 uses 33.3 rpm, leaving 2.7 rpm above the 4.0 rpm split reserve,
        // so Tier-2 accelerates safely to 90s (1.33 rpm) -> 19.5 min full cycle.
        let b_default = estimate_rpm_budget(
            25,
            38,
            Duration::from_secs(90),
            Duration::from_secs(240),
            3,
            40,
        );
        assert!((b_default.tier1_base_rpm - (50.0 * 60.0 / 90.0)).abs() < 0.01);
        assert_eq!(b_default.effective_tier2_poll, Duration::from_secs(90));
        assert_eq!(b_default.tier2_batches, 13);
        assert_eq!(b_default.tier2_full_cycle_secs, 13 * 90);
        assert!(b_default.headroom_rpm > 5.0);

        // Local hubs (27 Tier-1, 38 Tier-2, 90s/240s, max_rpm=40):
        // tier1 consumes 36.0 rpm (0.0 rpm left after 4.0 rpm split reserve),
        // so Tier-2 stays strictly at 240s (0.5 rpm) and warns near saturation.
        let b_sat = estimate_rpm_budget(
            27,
            38,
            Duration::from_secs(90),
            Duration::from_secs(240),
            3,
            40,
        );
        assert!((b_sat.tier1_base_rpm - 36.0).abs() < 0.01);
        assert_eq!(b_sat.effective_tier2_poll, Duration::from_secs(240));
        assert_eq!(b_sat.tier2_full_cycle_secs, 13 * 240);
        assert!(b_sat.near_saturation);

        // Raising max_rpm to 45 or tier1_poll to 105s gives headroom and clears warning (at 45 rpm).
        let b_45 = estimate_rpm_budget(
            27,
            38,
            Duration::from_secs(90),
            Duration::from_secs(240),
            3,
            45,
        );
        assert_eq!(b_45.effective_tier2_poll, Duration::from_secs(90));
        assert!(!b_45.near_saturation);

        let b_105 = estimate_rpm_budget(
            27,
            38,
            Duration::from_secs(105),
            Duration::from_secs(240),
            3,
            40,
        );
        assert_eq!(b_105.effective_tier2_poll, Duration::from_secs(105));
    }

    #[tokio::test]
    async fn immediate_circuit_open_preserves_tier2_cursor_and_poll_timestamp() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let requests_seen = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let req_count = Arc::clone(&requests_seen);
        let server = std::thread::spawn(move || {
            use std::io::{Read, Write};
            if let Ok((mut stream, _)) = listener.accept() {
                req_count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let resp =
                    "HTTP/1.1 401 Unauthorized\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let fv = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("S1").unwrap(),
                name: "Frankfurt(Main)Hbf".into(),
                lat: 50.107,
                lon: 8.663,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("6".into()),
                global_ref: None,
            })
            .unwrap();
        let _ = s1;
        let ts = chrono::NaiveDate::from_ymd_opt(2026, 12, 23)
            .unwrap()
            .and_hms_opt(12, 0, 0)
            .unwrap()
            .and_utc()
            .timestamp();
        let tt = Arc::new(b.build().unwrap());
        let clock: Arc<dyn Clock> = Arc::new(FixedClock(AtomicI64::new(ts)));
        let (audit, audit_task) = AuditBus::spawn(16, Arc::clone(&clock), None);
        let serve_cfg = ServeConfig {
            rt_openboards_enabled: true,
            allow_no_forecast: true,
            ..ServeConfig::default()
        };
        let state = AppState::new(serve_cfg, clock, audit, None).unwrap();
        state.world.set_rt_openboards_enabled(true);
        state.world.install_timetable(tt);

        let tmp =
            std::env::temp_dir().join(format!("rtr_ob_circuit_cursor_{}.json", std::process::id()));
        std::fs::write(
            &tmp,
            r#"{"hubs":[
              {"eva":"8010159","name":"Halle","lat":51.477,"lon":11.987,"tier":2,"hub_key":"halle"},
              {"eva":"8010101","name":"Erfurt","lat":50.972,"lon":11.038,"tier":2,"hub_key":"erfurt"},
              {"eva":"8003200","name":"Kassel","lat":51.312,"lon":9.446,"tier":2,"hub_key":"kassel"},
              {"eva":"8000115","name":"Fulda","lat":50.554,"lon":9.683,"tier":2,"hub_key":"fulda"}
            ]}"#,
        )
        .unwrap();

        let creds = OpenBoardsCredentials::from_lookup(|name| match name {
            ENV_API_KEY => Some("k".into()),
            ENV_CLIENT_ID => Some("c".into()),
            _ => None,
        })
        .unwrap();
        let src = Arc::new(
            OpenBoardsRtSource::new(
                OpenBoardsRtConfig {
                    base_url: format!("http://{addr}/open-boards/v1"),
                    stations_file: tmp.clone(),
                    stations_csv_file: None,
                    feed_id: "openboards".into(),
                    max_rpm: 40,
                    burst: 5,
                    lookahead_min: 180,
                    tier1_poll: Duration::from_secs(90),
                    tier2_poll: Duration::from_secs(240),
                    tier2_batch_size: 2,
                    allow_http_loopback: true,
                },
                creds,
            )
            .unwrap(),
        );
        // Seed a non-zero cursor to verify preservation rather than resetting to 0.
        {
            let mut g = src.inner.lock().unwrap();
            g.tier2_cursor = 2;
        }

        // First call hits HTTP 401 -> trips circuit breaker without completing a sweep.
        let st1 = Arc::clone(&state);
        let src1 = Arc::clone(&src);
        let err1 = tokio::task::spawn_blocking(move || src1.poll_once_blocking(&st1))
            .await
            .unwrap()
            .unwrap_err();
        assert!(err1.contains("401"), "unexpected first error: {err1}");
        {
            let g = src.inner.lock().unwrap();
            assert_eq!(
                g.tier2_cursor, 2,
                "401 before network completion must preserve cursor"
            );
            assert!(g.last_tier2_poll.is_none());
        }

        // Second call hits immediate CircuitOpen before any request hits the network.
        let st2 = Arc::clone(&state);
        let src2 = Arc::clone(&src);
        let err2 = tokio::task::spawn_blocking(move || src2.poll_once_blocking(&st2))
            .await
            .unwrap()
            .unwrap_err();
        assert!(
            err2.contains("circuit breaker open"),
            "unexpected second error: {err2}"
        );
        {
            let g = src.inner.lock().unwrap();
            assert_eq!(
                g.tier2_cursor, 2,
                "immediate CircuitOpen must preserve tier2_cursor"
            );
            assert!(
                g.last_tier2_poll.is_none(),
                "immediate CircuitOpen must preserve last_tier2_poll"
            );
        }
        assert_eq!(
            requests_seen.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "second poll must short-circuit without network IO"
        );

        server.join().unwrap();
        let _ = std::fs::remove_file(&tmp);
        drop(src);
        drop(state);
        audit_task.abort();
        let _ = audit_task.await;
    }
}
