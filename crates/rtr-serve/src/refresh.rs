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

use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{PoisonError, RwLock};
use std::time::Duration;

use rtr_core::{EpochSec, FeedId};
use rtr_ingest::{HealthCounters, decode_gtfs_rt_into_overlay};
use serde::Serialize;
use tokio::sync::Notify;

use crate::audit::AuditEvent;
use crate::state::AppState;

/// Optional observer called whenever a fetched RT frame's payload SHA-256
/// changes (e.g. Bronze archiving in `bins/rtr`'s `control` feature).
/// Must never block the routing hot path; keep work fast or offload to a
/// bounded background channel.
pub trait RtFrameObserver: Send + Sync {
    fn on_frame_changed(&self, feed_id: &str, raw_bytes: &[u8], fetched_ts: EpochSec);
}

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

/// Hard upper bound on a single GTFS-RT `.pb` file read (64 MiB).
pub const MAX_RT_FILE_BYTES: u64 = 64 * 1024 * 1024;
const FILE_READ_MAX_ATTEMPTS: usize = 3;
const FILE_READ_RETRY_DELAY: Duration = Duration::from_millis(25);

impl RtFrameSource for FileRtSource {
    fn fetch(&self) -> Result<Vec<u8>, String> {
        let mut last_err = String::new();
        for attempt in 0..FILE_READ_MAX_ATTEMPTS {
            let file = match std::fs::File::open(&self.path) {
                Ok(f) => f,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    return Err(format!("rt file unreadable: {}", e.kind()));
                }
                Err(e) => {
                    last_err = format!("rt file unreadable: {}", e.kind());
                    if attempt + 1 < FILE_READ_MAX_ATTEMPTS {
                        std::thread::sleep(FILE_READ_RETRY_DELAY);
                        continue;
                    }
                    return Err(last_err);
                }
            };
            let len_before = file
                .metadata()
                .map_err(|e| format!("rt file metadata unreadable: {}", e.kind()))?
                .len();
            if len_before > MAX_RT_FILE_BYTES {
                return Err(format!(
                    "rt file exceeds max size cap ({len_before} > {MAX_RT_FILE_BYTES} bytes)"
                ));
            }
            let mut buf = Vec::with_capacity(usize::try_from(len_before).unwrap_or(0));
            let read_res = file
                .try_clone()
                .map_err(|e| format!("rt file clone failed: {}", e.kind()))?
                .take(MAX_RT_FILE_BYTES + 1)
                .read_to_end(&mut buf);
            if let Err(e) = read_res {
                last_err = format!("rt file unreadable: {}", e.kind());
                if attempt + 1 < FILE_READ_MAX_ATTEMPTS {
                    std::thread::sleep(FILE_READ_RETRY_DELAY);
                    continue;
                }
                return Err(last_err);
            }
            if (buf.len() as u64) > MAX_RT_FILE_BYTES {
                return Err(format!(
                    "rt file exceeds max size cap (> {MAX_RT_FILE_BYTES} bytes)"
                ));
            }
            let len_after = file
                .metadata()
                .map_err(|e| format!("rt file metadata unreadable: {}", e.kind()))?
                .len();
            if buf.is_empty() || len_before != len_after || (buf.len() as u64) != len_before {
                last_err = "rt file changed or empty during read (possible torn write)".to_string();
                if attempt + 1 < FILE_READ_MAX_ATTEMPTS {
                    std::thread::sleep(FILE_READ_RETRY_DELAY);
                    continue;
                }
                return Err(last_err);
            }
            return Ok(buf);
        }
        Err(last_err)
    }
}

/// Coalescing refresh doorbell + counters + lifecycle state.
#[derive(Debug)]
pub struct RefreshTrigger {
    notify: Notify,
    trigger_runs: AtomicU64,
    runs: AtomicU64,
    failures: AtomicU64,
    in_flight: AtomicBool,
    pending_seq: AtomicU64,
    active_run_seq: AtomicU64,
    last_completed_seq: AtomicU64,
    last_outcome: RwLock<&'static str>,
}

impl Default for RefreshTrigger {
    fn default() -> Self {
        Self {
            notify: Notify::new(),
            trigger_runs: AtomicU64::new(0),
            runs: AtomicU64::new(0),
            failures: AtomicU64::new(0),
            in_flight: AtomicBool::new(false),
            pending_seq: AtomicU64::new(0),
            active_run_seq: AtomicU64::new(0),
            last_completed_seq: AtomicU64::new(0),
            last_outcome: RwLock::new("idle"),
        }
    }
}

/// Snapshot of refresh lifecycle state for SSE and `/api/health`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RefreshLifecycle {
    pub in_flight: bool,
    pub last_refresh_seq: u64,
    pub last_refresh_outcome: &'static str,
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
        let _ = self.trigger_with_seq();
    }

    /// Requests a refresh and returns `(refresh_seq, already_pending)`.
    pub fn trigger_with_seq(&self) -> (u64, bool) {
        let prev_pending = self.pending_seq.fetch_add(1, Ordering::SeqCst);
        let seq = prev_pending + 1;
        let already_pending = self.in_flight.load(Ordering::SeqCst)
            || prev_pending > self.last_completed_seq.load(Ordering::Acquire);
        self.notify.notify_one();
        (seq, already_pending)
    }

    pub async fn notified(&self) {
        self.notify.notified().await;
        self.trigger_runs.fetch_add(1, Ordering::Relaxed);
    }

    /// Marks the start of a refresh execution.
    pub fn begin_run(&self) -> u64 {
        self.runs.fetch_add(1, Ordering::Relaxed);
        self.in_flight.store(true, Ordering::SeqCst);
        let run_seq = self.pending_seq.load(Ordering::SeqCst);
        self.active_run_seq.store(run_seq, Ordering::Release);
        run_seq
    }

    /// Marks the end of a refresh execution with `"updated"`, `"no_change"`, or `"failed"`.
    pub fn finish_run(&self, outcome: &'static str) {
        let run_seq = self
            .active_run_seq
            .load(Ordering::Acquire)
            .max(self.last_completed_seq.load(Ordering::Acquire));
        *self
            .last_outcome
            .write()
            .unwrap_or_else(PoisonError::into_inner) = outcome;
        self.last_completed_seq
            .fetch_max(run_seq, Ordering::Release);
        self.in_flight.store(false, Ordering::Release);
    }

    pub fn lifecycle(&self) -> RefreshLifecycle {
        let in_flight = self.in_flight.load(Ordering::Acquire);
        let last_refresh_seq = self.last_completed_seq.load(Ordering::Acquire);
        let last_refresh_outcome = *self
            .last_outcome
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        RefreshLifecycle {
            in_flight,
            last_refresh_seq,
            last_refresh_outcome,
        }
    }

    /// Records that a refresh attempt started (for external refresh loops such
    /// as conditional HTTP polling in `bins/rtr`).
    pub fn record_run(&self) {
        self.runs.fetch_add(1, Ordering::Relaxed);
    }

    /// Records that a refresh attempt failed (for external refresh loops such
    /// as conditional HTTP polling in `bins/rtr`).
    pub fn record_failure(&self) {
        self.failures.fetch_add(1, Ordering::Relaxed);
    }

    pub fn stats(&self) -> RefreshStats {
        let triggers = self.pending_seq.load(Ordering::Relaxed);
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
    observer: Option<&dyn RtFrameObserver>,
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
    let tentative_gen = state.world.current_overlay_generation().saturating_add(1);
    let overlay = decode_gtfs_rt_into_overlay(
        &bytes,
        feed_id.clone(),
        now,
        &tt,
        &mut health,
        tentative_gen,
    )
    .map_err(|e| e.to_string())?;
    if let Some(today) = crate::reload::berlin_date(now) {
        health.reset_daily_counters_if_new_day(&today.format("%Y-%m-%d").to_string());
    }
    health.update_from_overlay(&tt, &overlay, now);
    // Reuse the SHA-256 digest already computed by decode_gtfs_rt_into_overlay
    // instead of hashing the raw protobuf bytes a second time.
    let new_hash = health
        .feed_state(&feed_id)
        .map(|s| s.last_payload_sha256.as_str());
    let changed = prev_hash.as_deref() != new_hash;
    let entity_count: u64 = overlay.feed_meta.iter().map(|m| m.entity_count).sum();
    let matched_trips: u64 = overlay.feed_meta.iter().map(|m| m.matched_trips).sum();
    let unmatched_ratio = if entity_count > 0 {
        Some(entity_count.saturating_sub(matched_trips) as f64 / entity_count as f64)
    } else {
        None
    };
    let Some(generation) = state.world.publish_overlay_with_meta(
        epoch,
        overlay,
        health,
        changed,
        Some(unmatched_ratio),
    ) else {
        return Err("discarded: timetable reloaded during decode".to_string());
    };
    if changed {
        if let Some(obs) = observer {
            obs.on_frame_changed(&state.config.rt_feed_id, &bytes, now);
        }
        state.notify_world_updated();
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
    refresh_once_with_observer(state, source, None).await
}

/// Same as [`refresh_once`], invoking an optional [`RtFrameObserver`] whenever
/// the payload content hash changes.
pub async fn refresh_once_with_observer(
    state: &Arc<AppState>,
    source: &Arc<dyn RtFrameSource>,
    observer: Option<&Arc<dyn RtFrameObserver>>,
) -> Result<RefreshOutcome, String> {
    state.refresh.begin_run();
    state.emit_world_event();
    let st = Arc::clone(state);
    let src = Arc::clone(source);
    let obs = observer.cloned();
    let result = tokio::task::spawn_blocking(move || refresh_blocking(&st, &*src, obs.as_deref()))
        .await
        .map_err(|e| format!("refresh task failed: {e}"))
        .and_then(|r| r);
    match &result {
        Ok(o) => {
            state
                .refresh
                .finish_run(if o.changed { "updated" } else { "no_change" });
            state.audit.emit(AuditEvent::RefreshApplied {
                changed: o.changed,
                entity_count: o.entity_count,
                matched_trips: o.matched_trips,
                overlay_generation: o.overlay_generation,
            });
        }
        Err(reason) => {
            state.refresh.failures.fetch_add(1, Ordering::Relaxed);
            state.refresh.finish_run("failed");
            state.audit.emit(AuditEvent::RefreshFailed {
                reason: reason.clone(),
            });
        }
    }
    state.emit_world_event();
    result
}

/// Poll + trigger loop. The first tick fires immediately.
pub async fn run_refresh_loop(
    state: Arc<AppState>,
    source: Arc<dyn RtFrameSource>,
    poll: Duration,
) {
    run_refresh_loop_with_observer(state, source, poll, None).await;
}

/// Same as [`run_refresh_loop`], invoking an optional [`RtFrameObserver`] on
/// every changed RT frame.
pub async fn run_refresh_loop_with_observer(
    state: Arc<AppState>,
    source: Arc<dyn RtFrameSource>,
    poll: Duration,
    observer: Option<Arc<dyn RtFrameObserver>>,
) {
    let mut interval = tokio::time::interval(poll.max(Duration::from_secs(1)));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = interval.tick() => {}
            () = state.refresh.notified() => {}
        }
        if let Err(reason) = refresh_once_with_observer(&state, &source, observer.as_ref()).await {
            tracing::warn!(%reason, "RT refresh failed");
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn trigger_during_in_flight_run_does_not_advance_completed_seq() {
        let rt = RefreshTrigger::default();

        // First trigger registers seq=1 and is not already pending.
        let (seq1, pending1) = rt.trigger_with_seq();
        assert_eq!(seq1, 1);
        assert!(!pending1);

        // Second trigger while seq=1 is queued reports already_pending=true.
        let (seq2, pending2) = rt.trigger_with_seq();
        assert_eq!(seq2, 2);
        assert!(pending2);

        // Start a run capturing seq=2 as its target.
        let run_seq = rt.begin_run();
        assert_eq!(run_seq, 2);
        assert!(rt.lifecycle().in_flight);

        // Trigger arrives mid-flight -> seq=3, already_pending=true.
        let (seq3, pending3) = rt.trigger_with_seq();
        assert_eq!(seq3, 3);
        assert!(pending3);

        // Completing the in-flight run must only advance last_completed_seq to run_seq (2), NOT 3!
        rt.finish_run("updated");
        let lc1 = rt.lifecycle();
        assert!(!lc1.in_flight);
        assert_eq!(lc1.last_refresh_seq, 2);
        assert_eq!(lc1.last_refresh_outcome, "updated");

        // Follow-up run picks up seq=3 and completes it.
        let run_seq2 = rt.begin_run();
        assert_eq!(run_seq2, 3);
        rt.finish_run("no_change");
        let lc2 = rt.lifecycle();
        assert!(!lc2.in_flight);
        assert_eq!(lc2.last_refresh_seq, 3);
        assert_eq!(lc2.last_refresh_outcome, "no_change");

        // After everything settled, a fresh trigger reports already_pending=false.
        let (seq4, pending4) = rt.trigger_with_seq();
        assert_eq!(seq4, 4);
        assert!(!pending4);
    }

    #[test]
    fn concurrent_triggers_issue_unique_seqs_and_single_leader() {
        let rt = std::sync::Arc::new(RefreshTrigger::default());
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let r = std::sync::Arc::clone(&rt);
                std::thread::spawn(move || r.trigger_with_seq())
            })
            .collect();
        let results: Vec<(u64, bool)> = threads.into_iter().map(|t| t.join().unwrap()).collect();
        let mut seqs: Vec<u64> = results.iter().map(|(s, _)| *s).collect();
        seqs.sort_unstable();
        assert_eq!(seqs, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        let non_pending = results.iter().filter(|(_, p)| !*p).count();
        assert_eq!(non_pending, 1, "results={results:?}");
    }
}
