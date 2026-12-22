//! Readiness / health classification (anti-stale, anti-freeze contract).
//!
//! `degraded_reason` precedence (first match wins):
//! 1. `missing_feed` — timetable unloaded, or RT required but never received;
//! 2. `model_checksum_failed` — the model loader flagged an Ed25519/CRC/NaN
//!    failure (sticky until cleared by a verified model reload; an `N-1` model
//!    may still be serving; see shadow `rollback`);
//! 3. `inference_failed` — live forecast inference failed independently of
//!    model verification (mapped to `DegradedReason::ForecastStale` on the
//!    typed `rtr-core` enum while surfaced as `"inference_failed"` in HTTP JSON,
//!    `degraded_flags`, and `rtr_inference_failed`; auto-cleared on
//!    `World::publish_forecast`);
//! 4. `rt_frozen` — a feed's payload content hash has not changed for
//!    `> rt_freeze_threshold_sec` (HTTP 200s that bump `fetched_ts` do **not**
//!    count as progress);
//! 5. `forecast_stale` — forecast age `> 900 s`, degraded, or missing.
//!
//! `--allow-no-forecast` turns only the *missing* forecast case into a ready-
//! but-degraded mode, flagged `"no_forecast_allowed"` in `degraded_flags`; a
//! *stale* forecast still fails readiness, and no quantiles are ever invented.

use rtr_core::{DegradedReason, EpochSec, HealthSnapshot};
use rtr_routing::{ForecastAvailability, ForecastSource};
use serde::Serialize;

use crate::state::AppState;
use crate::world::{Generations, WorldSnapshot};

/// Forecast section of readiness/health payloads.
#[derive(Debug, Clone, Serialize)]
pub struct ForecastStatus {
    pub availability: ForecastAvailability,
    pub generation: u64,
    pub label: String,
    pub generated_at: Option<EpochSec>,
    pub age_sec: Option<i64>,
    pub bundle_sha256: Option<String>,
}

/// RT section of readiness/health payloads.
#[derive(Debug, Clone, Serialize)]
pub struct RtStatus {
    pub required: bool,
    pub feeds: usize,
    pub snapshot_ts: Option<EpochSec>,
    pub entity_count: u64,
    pub matched_trips: u64,
}

/// Full assessment shared by `/readyz` and `/api/health`.
#[derive(Debug, Clone, Serialize)]
pub struct Assessment {
    pub ready: bool,
    pub degraded: bool,
    pub degraded_reason: DegradedReason,
    pub degraded_flags: Vec<&'static str>,
    pub inference_failed: bool,
    pub timetable_loaded: bool,
    pub forecast: ForecastStatus,
    pub rt: RtStatus,
    pub generations: Generations,
    #[serde(skip)]
    pub health: HealthSnapshot,
}

impl Assessment {
    /// Wire string for `degraded_reason`.
    ///
    /// Returns `"inference_failed"` when `inference_failed` is the active
    /// cause (represented as `DegradedReason::ForecastStale` on the typed
    /// `rtr-core` enum because `rtr-core` is unchanged in this crate).
    pub const fn degraded_reason_str(&self) -> &'static str {
        if self.inference_failed && matches!(self.degraded_reason, DegradedReason::ForecastStale) {
            "inference_failed"
        } else {
            match self.degraded_reason {
                DegradedReason::None => "none",
                DegradedReason::ForecastStale => "forecast_stale",
                DegradedReason::RtFrozen => "rt_frozen",
                DegradedReason::ModelChecksumFailed => "model_checksum_failed",
                DegradedReason::MissingFeed => "missing_feed",
            }
        }
    }
}

/// Classifies serving health at `now` against an already-captured
/// [`WorldSnapshot`] (reusing the cached `health.active_delayed_trips` computed
/// during refresh — never linearly scanning `overlay.trips` on the hot path).
pub fn assess_for_snapshot(
    state: &AppState,
    snapshot: Option<&WorldSnapshot>,
    now: EpochSec,
) -> Assessment {
    let world = &state.world;
    let owned_forecast;
    let forecast = match snapshot {
        Some(s) => s.forecast.as_ref(),
        None => {
            owned_forecast = world.forecast_slot().load_full();
            owned_forecast.as_ref()
        }
    };
    let meta = forecast.meta();
    let availability = meta.effective_availability(now);
    let age_sec = meta.generated_at.and_then(|ts| now.checked_sub(ts));
    let forecast_status = ForecastStatus {
        availability,
        generation: forecast.generation,
        label: forecast.label.clone(),
        generated_at: meta.generated_at,
        age_sec,
        bundle_sha256: meta.bundle_sha256.clone(),
    };

    let timetable_loaded = snapshot.is_some() || world.is_loaded();
    let counters = world.health();
    let mut health = counters.snapshot(now);

    let (rt_feeds, rt_ts, rt_entities, rt_matched) = match snapshot {
        Some(s) => (
            s.overlay.feed_meta.len(),
            s.overlay.snapshot_ts,
            s.overlay.feed_meta.iter().map(|m| m.entity_count).sum(),
            s.overlay.feed_meta.iter().map(|m| m.matched_trips).sum(),
        ),
        None => (0, None, 0, 0),
    };

    let inference_failed = world.inference_failed();
    let mut flags: Vec<&'static str> = Vec::new();
    let mut reason = DegradedReason::None;
    // Precedence (matches module docs):
    // 1. missing_feed -> 2. model_checksum_failed -> 3. inference_failed
    // -> 4. rt_frozen -> 5. forecast_stale
    if !timetable_loaded || (state.config.require_rt && health.feeds.is_empty()) {
        reason = DegradedReason::MissingFeed;
    } else if world.model_checksum_failed() {
        reason = DegradedReason::ModelChecksumFailed;
    } else if inference_failed {
        // rtr-core::DegradedReason has no InferenceFailed variant (owned in a
        // separate crate); map to ForecastStale on the typed enum while surfacing
        // `"inference_failed"` in HTTP JSON, `degraded_flags`, and `/metrics`.
        reason = DegradedReason::ForecastStale;
    } else if health.degraded_reason == DegradedReason::RtFrozen {
        reason = DegradedReason::RtFrozen;
    } else {
        match availability {
            ForecastAvailability::Available => {}
            ForecastAvailability::Degraded(r) => reason = r,
            ForecastAvailability::Missing => {
                if state.config.allow_no_forecast {
                    flags.push("no_forecast_allowed");
                } else {
                    reason = DegradedReason::ForecastStale;
                }
            }
        }
    }
    if inference_failed {
        flags.push("inference_failed");
    }
    if !state.config.require_rt {
        flags.push("rt_not_required");
    }
    if rt_entities > 0 && rt_matched == 0 {
        flags.push("rt_unmatched");
    }

    health.degraded_reason = reason;
    let ready = reason.is_healthy();
    let degraded = !reason.is_healthy() || flags.contains(&"no_forecast_allowed");
    let generations = snapshot.map_or_else(
        || Generations {
            timetable: 0,
            overlay: 0,
            forecast: forecast.generation,
        },
        |s| s.generations,
    );
    Assessment {
        ready,
        degraded,
        degraded_reason: reason,
        degraded_flags: flags,
        inference_failed,
        timetable_loaded,
        forecast: forecast_status,
        rt: RtStatus {
            required: state.config.require_rt,
            feeds: rt_feeds,
            snapshot_ts: rt_ts,
            entity_count: rt_entities,
            matched_trips: rt_matched,
        },
        generations,
        health,
    }
}

/// Classifies serving health at `now`. Cheap; safe on the hot path.
pub fn assess(state: &AppState, now: EpochSec) -> Assessment {
    let snapshot = state.world.snapshot().ok();
    assess_for_snapshot(state, snapshot.as_ref(), now)
}
