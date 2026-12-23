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

use rtr_core::{DegradedReason, EpochSec, FeedHealth, HealthSnapshot};
use rtr_routing::{ForecastAvailability, ForecastSource};
use serde::Serialize;

use crate::config::RtMergeMode;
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
    pub primary_source: String,
    pub active_sources: Vec<String>,
    pub fallback_active: bool,
    pub commercial_gated_active: bool,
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

fn is_feed_frozen(feed: &FeedHealth, now: EpochSec, threshold_sec: i64) -> bool {
    now.checked_sub(feed.last_entity_change_ts)
        .is_some_and(|age| age > threshold_sec.max(1))
}

fn classify_active_sources(
    snapshot: Option<&WorldSnapshot>,
    openboards_enabled: bool,
    openboards_feed_id: &str,
    siri_feed_id: Option<&str>,
) -> Vec<String> {
    let Some(s) = snapshot else {
        return Vec::new();
    };
    let mut has_ob = s.overlay.contains_commercial_gated();
    let mut has_siri = false;
    let mut has_gtfs = false;
    for fm in &s.overlay.feed_meta {
        let fid = fm.feed_id.as_str();
        if fm.is_commercial_gated() || (openboards_enabled && fid == openboards_feed_id) {
            has_ob = true;
        } else if siri_feed_id.is_some_and(|sid| fid == sid) || fid.contains("siri") {
            has_siri = true;
        } else {
            has_gtfs = true;
        }
    }
    let mut out = Vec::with_capacity(3);
    if has_ob {
        out.push("openboards".to_string());
    }
    if has_siri {
        out.push("siri".to_string());
    }
    if has_gtfs {
        out.push("gtfs-rt".to_string());
    }
    out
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

    let merge_mode = state.config.merge_mode();
    let openboards_enabled = state.config.rt_openboards_enabled || world.rt_openboards_enabled();
    let openboards_feed_id = world.rt_openboards_feed_id();
    let effective_ob_feed_id = if openboards_feed_id.is_empty() {
        state.config.rt_openboards_feed_id.clone()
    } else {
        openboards_feed_id
    };
    let siri_configured = state.config.rt_siri_url.is_some() || world.rt_siri_configured();
    let siri_feed_id = world.rt_siri_feed_id();
    let multi_feed_mode = openboards_enabled || siri_configured;
    let rt_sources = world.rt_sources_snapshot();
    let threshold = state.config.rt_freeze_threshold_sec.max(1);

    let is_ob_feed = |f: &FeedHealth| -> bool {
        openboards_enabled && f.feed_id.as_str() == effective_ob_feed_id
    };
    let is_siri_feed = |f: &FeedHealth| -> bool {
        siri_feed_id
            .as_deref()
            .is_some_and(|sid| f.feed_id.as_str() == sid)
            || f.feed_id.as_str().contains("siri")
    };

    let ob_feed = health.feeds.iter().find(|f| is_ob_feed(f));
    let ob_fresh = openboards_enabled
        && !rt_sources.openboards_circuit_open
        && ob_feed.is_some_and(|f| !is_feed_frozen(f, now, threshold));
    let siri_feed = health.feeds.iter().find(|f| is_siri_feed(f));
    let siri_fresh = siri_configured
        && !rt_sources.siri_degraded
        && siri_feed.is_some_and(|f| !is_feed_frozen(f, now, threshold));
    let base_fresh = health
        .feeds
        .iter()
        .any(|f| !is_ob_feed(f) && !is_siri_feed(f) && !is_feed_frozen(f, now, threshold));
    let any_fresh = ob_fresh || siri_fresh || base_fresh;

    let rt_frozen_effective = if health.feeds.is_empty() {
        false
    } else if merge_mode == RtMergeMode::PrimaryOnly && openboards_enabled {
        !ob_fresh
    } else if multi_feed_mode {
        !any_fresh
    } else {
        health.degraded_reason == DegradedReason::RtFrozen
    };

    let primary_fallback_active = multi_feed_mode
        && openboards_enabled
        && !ob_fresh
        && (base_fresh || siri_fresh)
        && merge_mode != RtMergeMode::PrimaryOnly;
    let siri_degraded_flag =
        siri_configured && !siri_fresh && (base_fresh || ob_fresh || rt_sources.siri_degraded);

    let active_sources = classify_active_sources(
        snapshot,
        openboards_enabled,
        &effective_ob_feed_id,
        siri_feed_id.as_deref(),
    );
    let primary_source = active_sources
        .first()
        .cloned()
        .unwrap_or_else(|| "none".to_string());
    let commercial_gated_active = snapshot.is_some_and(|s| s.overlay.contains_commercial_gated())
        || rt_sources.commercial_gated_active;
    let fallback_active = rt_sources.fallback_active || primary_fallback_active;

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
    } else if rt_frozen_effective {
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
    if primary_fallback_active {
        flags.push("rt_primary_fallback_active");
    }
    if siri_degraded_flag {
        flags.push("rt_siri_degraded");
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
            primary_source,
            active_sources,
            fallback_active,
            commercial_gated_active,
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use rtr_core::{
        Clock, ClusterEpoch, FeedId, LevelTag, OpenLicense, RouteId, SchedEpoch, StopId, TripId,
        TzId,
    };
    use rtr_ingest::HealthCounters;
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, Timetable, TimetableBuilder,
        TransferPolicy,
    };
    use crate::audit::AuditBus;
    use crate::config::ServeConfig;
    use crate::forecast::ForecastSnapshot;
    use crate::state::AppState;

    fn mini_timetable() -> Arc<Timetable> {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let fv = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("S1").unwrap(),
                name: "S1".into(),
                lat: 50.0,
                lon: 8.0,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed: fv,
                id: RouteId::new("R1").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "ICE 1".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let d = chrono::NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();
        b.add_trip(RawTrip {
            feed: fv,
            line_key: line,
            id: TripId::new("T1").unwrap(),
            service_date: d,
            short_name: "ICE 1".into(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![(
                s1,
                StopTime {
                    arr: SchedEpoch::from_utc(1_000),
                    dep: SchedEpoch::from_utc(1_000),
                    seq: 1,
                    pickup: true,
                    drop_off: true,
                },
            )],
        });
        Arc::new(b.build().unwrap())
    }

    struct TestClock(i64);

    impl Clock for TestClock {
        fn now_epoch_sec(&self) -> EpochSec {
            EpochSec::new(self.0)
        }
    }

    fn make_state(cfg: ServeConfig, now: i64) -> Arc<AppState> {
        let clock: Arc<dyn Clock> = Arc::new(TestClock(now));
        let (audit, _rx) = AuditBus::new(16, Arc::clone(&clock));
        let state = AppState::new(cfg, clock, audit, None).unwrap();
        state.world.install_timetable(mini_timetable());
        state
            .world
            .set_forecast(ForecastSnapshot::none(0, EpochSec::new(now)));
        state
    }

    #[test]
    fn multi_feed_single_freeze_stays_ready_with_flags() {
        let cfg = ServeConfig {
            allow_no_forecast: true,
            require_rt: true,
            rt_freeze_threshold_sec: 900,
            rt_openboards_enabled: true,
            rt_siri_url: Some("https://example.test/siri".into()),
            ..Default::default()
        };
        let state = make_state(cfg, 3000);
        let epoch = state.world.epoch();

        let mut hc = HealthCounters::new(900);
        // gtfs_rt is fresh (changed at 2900)
        hc.record_feed_payload(
            FeedId::new("gtfs_rt").unwrap(),
            b"fresh",
            EpochSec::new(2900),
            10,
        );
        // openboards is frozen (last changed at 1000)
        hc.record_feed_payload(
            FeedId::new("openboards").unwrap(),
            b"stale-ob",
            EpochSec::new(1000),
            10,
        );
        // siri is frozen (last changed at 1000)
        hc.record_feed_payload(
            FeedId::new("siri_hasaname").unwrap(),
            b"stale-siri",
            EpochSec::new(1000),
            10,
        );
        assert!(
            state
                .world
                .publish_overlay(epoch, rtr_timetable::RtOverlay::empty(), hc)
        );

        let a = assess(&state, EpochSec::new(3000));
        assert!(a.ready);
        assert_eq!(a.degraded_reason_str(), "none");
        assert!(a.degraded_flags.contains(&"rt_primary_fallback_active"));
        assert!(a.degraded_flags.contains(&"rt_siri_degraded"));
        assert!(a.rt.fallback_active);
    }

    #[test]
    fn multi_feed_all_frozen_returns_rt_frozen() {
        let cfg = ServeConfig {
            allow_no_forecast: true,
            require_rt: true,
            rt_freeze_threshold_sec: 900,
            rt_openboards_enabled: true,
            ..Default::default()
        };
        let state = make_state(cfg, 3000);
        let epoch = state.world.epoch();

        let mut hc = HealthCounters::new(900);
        hc.record_feed_payload(
            FeedId::new("gtfs_rt").unwrap(),
            b"stale-gtfs",
            EpochSec::new(1000),
            10,
        );
        hc.record_feed_payload(
            FeedId::new("openboards").unwrap(),
            b"stale-ob",
            EpochSec::new(1000),
            10,
        );
        assert!(
            state
                .world
                .publish_overlay(epoch, rtr_timetable::RtOverlay::empty(), hc)
        );

        let a = assess(&state, EpochSec::new(3000));
        assert!(!a.ready);
        assert_eq!(a.degraded_reason_str(), "rt_frozen");
    }

    #[test]
    fn primary_only_mode_fails_when_openboards_frozen() {
        let cfg = ServeConfig {
            allow_no_forecast: true,
            require_rt: true,
            rt_freeze_threshold_sec: 900,
            rt_openboards_enabled: true,
            rt_merge_mode: "primary-only".into(),
            ..Default::default()
        };
        let state = make_state(cfg, 3000);
        let epoch = state.world.epoch();

        let mut hc = HealthCounters::new(900);
        hc.record_feed_payload(
            FeedId::new("gtfs_rt").unwrap(),
            b"fresh-gtfs",
            EpochSec::new(2950),
            10,
        );
        hc.record_feed_payload(
            FeedId::new("openboards").unwrap(),
            b"stale-ob",
            EpochSec::new(1000),
            10,
        );
        assert!(
            state
                .world
                .publish_overlay(epoch, rtr_timetable::RtOverlay::empty(), hc)
        );

        let a = assess(&state, EpochSec::new(3000));
        assert!(!a.ready);
        assert_eq!(a.degraded_reason_str(), "rt_frozen");
    }
}
