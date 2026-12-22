//! Latest-wins single-flight RT refresh (separate from the routing pool).
//!
//! [`RefreshTrigger`] is a coalescing doorbell (`tokio::sync::Notify` stores at
//! most one permit), and exactly one task ([`run_refresh_loop`]) consumes it,
//! so a burst of triggers while a decode is in flight collapses into a single
//! follow-up run. Decoding runs on `spawn_blocking`, never on the routing
//! pool, so a slow RT/inference tick cannot stall `/api/route` (and vice
//! versa). The `Timetable` is never touched: only `Arc<RtOverlay>` and the
//! health counters are swapped, and only if no timetable reload raced the
//! decode ([`crate::World::publish_overlay`]).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use rtr_core::FeedId;
use rtr_ingest::{HealthCounters, decode_gtfs_rt_into_overlay};
use serde::Serialize;
use tokio::sync::Notify;

use crate::audit::AuditEvent;
use crate::state::AppState;

/// Source of raw GTFS-RT protobuf frames (blocking; called on `spawn_blocking`).
pub trait RtFrameSource: Send + Sync {
    fn fetch(&self) -> Result<Vec<u8>, String>;
}

/// Polls a local GTFS-RT `.pb` file (safe side-by-side verification without
/// touching live endpoints).
#[derive(Debug, Clone)]
pub struct FileRtSource {
    path: PathBuf,
}

impl FileRtSource {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }
}

impl RtFrameSource for FileRtSource {
    fn fetch(&self) -> Result<Vec<u8>, String> {
        std::fs::read(&self.path).map_err(|e| format!("rt file unreadable: {}", e.kind()))
    }
}

/// Coalescing refresh doorbell + counters.
#[derive(Debug, Default)]
pub struct RefreshTrigger {
    notify: Notify,
    triggers: AtomicU64,
    trigger_runs: AtomicU64,
    runs: AtomicU64,
    failures: AtomicU64,
}

/// Serializable counters (`/admin/status`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RefreshStats {
    pub triggers: u64,
    /// Triggers that were absorbed into an already pending/in-flight run.
    pub coalesced: u64,
    pub runs: u64,
    pub failures: u64,
}

impl RefreshTrigger {
    /// Requests a refresh; never blocks and never queues more than one.
    pub fn trigger(&self) {
        self.triggers.fetch_add(1, Ordering::Relaxed);
        self.notify.notify_one();
    }

    pub async fn notified(&self) {
        self.notify.notified().await;
        self.trigger_runs.fetch_add(1, Ordering::Relaxed);
    }

    pub fn stats(&self) -> RefreshStats {
        let triggers = self.triggers.load(Ordering::Relaxed);
        RefreshStats {
            triggers,
            coalesced: triggers.saturating_sub(self.trigger_runs.load(Ordering::Relaxed)),
            runs: self.runs.load(Ordering::Relaxed),
            failures: self.failures.load(Ordering::Relaxed),
        }
    }
}

/// Result of one applied refresh.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RefreshOutcome {
    /// Payload content hash differed from the previous frame.
    pub changed: bool,
    pub entity_count: u64,
    pub matched_trips: u64,
    pub overlay_generation: u64,
}

fn refresh_blocking(
    state: &AppState,
    source: &dyn RtFrameSource,
) -> Result<RefreshOutcome, String> {
    let epoch = state.world.epoch();
    if epoch & 1 == 1 {
        return Err("timetable swap in flight".to_string());
    }
    let tt = state
        .world
        .timetable()
        .ok_or_else(|| "timetable not loaded".to_string())?;
    let bytes = source.fetch()?;
    let now = state.now();
    let feed_id = FeedId::new(&state.config.rt_feed_id).map_err(|e| e.to_string())?;
    let mut health: HealthCounters = (*state.world.health()).clone();
    let prev_hash = health
        .feed_state(&feed_id)
        .map(|s| s.last_payload_sha256.clone());
    let generation = state.world.next_overlay_generation();
    let overlay = decode_gtfs_rt_into_overlay(&bytes, feed_id, now, &tt, &mut health, generation)
        .map_err(|e| e.to_string())?;
    health.update_from_overlay(&tt, &overlay, now);
    let changed = prev_hash.as_deref() != Some(HealthCounters::payload_hash(&bytes).as_str());
    let entity_count = overlay.feed_meta.iter().map(|m| m.entity_count).sum();
    let matched_trips = overlay.feed_meta.iter().map(|m| m.matched_trips).sum();
    if !state.world.publish_overlay(epoch, overlay, health) {
        return Err("discarded: timetable reloaded during decode".to_string());
    }
    Ok(RefreshOutcome {
        changed,
        entity_count,
        matched_trips,
        overlay_generation: generation,
    })
}

/// Runs exactly one refresh on the blocking pool and records audit events.
pub async fn refresh_once(
    state: &Arc<AppState>,
    source: &Arc<dyn RtFrameSource>,
) -> Result<RefreshOutcome, String> {
    state.refresh.runs.fetch_add(1, Ordering::Relaxed);
    let st = Arc::clone(state);
    let src = Arc::clone(source);
    let result = tokio::task::spawn_blocking(move || refresh_blocking(&st, &*src))
        .await
        .map_err(|e| format!("refresh task failed: {e}"))
        .and_then(|r| r);
    match &result {
        Ok(o) => {
            state.audit.emit(AuditEvent::RefreshApplied {
                changed: o.changed,
                entity_count: o.entity_count,
                matched_trips: o.matched_trips,
                overlay_generation: o.overlay_generation,
            });
        }
        Err(reason) => {
            state.refresh.failures.fetch_add(1, Ordering::Relaxed);
            state.audit.emit(AuditEvent::RefreshFailed {
                reason: reason.clone(),
            });
        }
    }
    result
}

/// Poll + trigger loop. The first tick fires immediately.
pub async fn run_refresh_loop(
    state: Arc<AppState>,
    source: Arc<dyn RtFrameSource>,
    poll: Duration,
) {
    let mut interval = tokio::time::interval(poll.max(Duration::from_secs(1)));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = interval.tick() => {}
            () = state.refresh.notified() => {}
        }
        if let Err(reason) = refresh_once(&state, &source).await {
            tracing::warn!(%reason, "RT refresh failed");
        }
    }
}
