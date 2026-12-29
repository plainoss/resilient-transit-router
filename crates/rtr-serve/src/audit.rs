//! Non-blocking typed audit event bus.
//!
//! Handlers call [`AuditBus::emit`], which is a single `try_send` on a bounded
//! `mpsc` channel: it can never block or await. When the consumer falls behind
//! (or no consumer is attached) events are dropped and counted in
//! [`AuditStats::dropped`] instead of applying back-pressure to `/api/route`.
//! An optional JSONL append sink persists every accepted event.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use arc_swap::ArcSwapOption;
use rtr_core::{Clock, DegradedReason};
use serde::Serialize;
use tokio::io::AsyncWriteExt;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::world::Generations;

/// Default bounded queue depth.
pub const DEFAULT_AUDIT_CAPACITY: usize = 1024;

/// Typed audit events. Serialized as `{"kind": "...", ...}`.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AuditEvent {
    RouteServed {
        origin: String,
        destination: String,
        mode: String,
        risk: String,
        n_itineraries: usize,
        forecast_availability: String,
        degraded: bool,
        latency_ms: u64,
        manifest_sha256: String,
        generations: Generations,
    },
    RouteRejected {
        status: u16,
        reason: String,
    },
    RefreshApplied {
        changed: bool,
        entity_count: u64,
        matched_trips: u64,
        overlay_generation: u64,
    },
    RefreshFailed {
        reason: String,
    },
    TimetableReloaded {
        timetable_generation: u64,
        stops: usize,
        trips: usize,
    },
    ShadowCompared {
        same_best_tradeoff: bool,
        same_itinerary_set: bool,
        mean_abs_delta_expected_min: Option<f64>,
    },
    ReadinessChanged {
        ready: bool,
        degraded_reason: DegradedReason,
    },
}

impl AuditEvent {
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::RouteServed { .. } => "route_served",
            Self::RouteRejected { .. } => "route_rejected",
            Self::RefreshApplied { .. } => "refresh_applied",
            Self::RefreshFailed { .. } => "refresh_failed",
            Self::TimetableReloaded { .. } => "timetable_reloaded",
            Self::ShadowCompared { .. } => "shadow_compared",
            Self::ReadinessChanged { .. } => "readiness_changed",
        }
    }
}

/// Envelope written to the queue / JSONL sink.
#[derive(Debug, Clone, Serialize)]
pub struct AuditEnvelope {
    pub seq: u64,
    pub ts: i64,
    pub event: AuditEvent,
}

/// Point-in-time audit counters (returned by `/admin/audit-stats`).
#[derive(Debug, Clone, Serialize)]
pub struct AuditStats {
    pub capacity: usize,
    pub emitted: u64,
    pub dropped: u64,
    pub written: u64,
    pub write_errors: u64,
    pub jsonl_sink: bool,
    pub by_kind: BTreeMap<String, u64>,
}

struct AuditCore {
    capacity: usize,
    clock: Arc<dyn Clock>,
    seq: AtomicU64,
    emitted: AtomicU64,
    dropped: AtomicU64,
    written: AtomicU64,
    write_errors: AtomicU64,
    jsonl_sink: std::sync::atomic::AtomicBool,
    by_kind: Mutex<BTreeMap<&'static str, u64>>,
}

impl AuditCore {
    fn stats(&self) -> AuditStats {
        let by_kind = self
            .by_kind
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|(k, v)| ((*k).to_string(), *v))
            .collect();
        AuditStats {
            capacity: self.capacity,
            emitted: self.emitted.load(Ordering::Relaxed),
            dropped: self.dropped.load(Ordering::Relaxed),
            written: self.written.load(Ordering::Relaxed),
            write_errors: self.write_errors.load(Ordering::Relaxed),
            jsonl_sink: self.jsonl_sink.load(Ordering::Relaxed),
            by_kind,
        }
    }

    fn record_kind(&self, kind: &'static str) {
        let mut map = self
            .by_kind
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *map.entry(kind).or_insert(0) += 1;
    }
}

/// Cheap-to-clone producer handle.
#[derive(Clone)]
pub struct AuditBus {
    core: Arc<AuditCore>,
    tx: Arc<ArcSwapOption<mpsc::Sender<AuditEnvelope>>>,
}

impl std::fmt::Debug for AuditBus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuditBus")
            .field("capacity", &self.core.capacity)
            .finish_non_exhaustive()
    }
}

/// Consumer half; hand it to [`drain`] (or drain manually in tests).
pub struct AuditReceiver(pub mpsc::Receiver<AuditEnvelope>);

impl AuditBus {
    /// Creates a bounded bus without spawning a consumer.
    pub fn new(capacity: usize, clock: Arc<dyn Clock>) -> (Self, AuditReceiver) {
        let capacity = capacity.max(1);
        let (tx, rx) = mpsc::channel(capacity);
        let bus = Self {
            core: Arc::new(AuditCore {
                capacity,
                clock,
                seq: AtomicU64::new(0),
                emitted: AtomicU64::new(0),
                dropped: AtomicU64::new(0),
                written: AtomicU64::new(0),
                write_errors: AtomicU64::new(0),
                jsonl_sink: std::sync::atomic::AtomicBool::new(false),
                by_kind: Mutex::new(BTreeMap::new()),
            }),
            tx: Arc::new(ArcSwapOption::from_pointee(tx)),
        };
        (bus, AuditReceiver(rx))
    }

    /// Creates a bus and spawns the drain task on the current tokio runtime.
    pub fn spawn(
        capacity: usize,
        clock: Arc<dyn Clock>,
        jsonl_path: Option<PathBuf>,
    ) -> (Self, JoinHandle<()>) {
        let (bus, rx) = Self::new(capacity, clock);
        let core = Arc::clone(&bus.core);
        let handle = tokio::spawn(async move { drain_core(rx, core, jsonl_path).await });
        (bus, handle)
    }

    /// Closes the producer side so the drain loop flushes buffered events and
    /// exits cleanly, even if cloned `AuditBus` handles remain alive.
    pub fn close(&self) {
        self.tx.store(None);
    }

    /// Non-blocking emit. Returns `true` when the event was queued.
    pub fn emit(&self, event: AuditEvent) -> bool {
        let tx_guard = self.tx.load();
        let Some(tx) = tx_guard.as_ref() else {
            self.core.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let seq = self.core.seq.fetch_add(1, Ordering::Relaxed);
        let envelope = AuditEnvelope {
            seq,
            ts: self.core.clock.now_epoch_sec().get(),
            event,
        };
        match tx.try_send(envelope) {
            Ok(()) => {
                self.core.emitted.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(_) => {
                self.core.dropped.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    pub fn stats(&self) -> AuditStats {
        self.core.stats()
    }
}

/// Consumer loop: counts events per kind and appends JSONL lines when a sink
/// path is configured. Sink I/O failures are counted, never propagated.
pub async fn drain(rx: AuditReceiver, bus: AuditBus, jsonl_path: Option<PathBuf>) {
    let core = Arc::clone(&bus.core);
    drop(bus);
    drain_core(rx, core, jsonl_path).await;
}

async fn drain_core(mut rx: AuditReceiver, core: Arc<AuditCore>, jsonl_path: Option<PathBuf>) {
    let mut file = match jsonl_path {
        Some(path) => {
            match tokio::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .await
            {
                Ok(f) => {
                    core.jsonl_sink.store(true, Ordering::Relaxed);
                    Some(f)
                }
                Err(err) => {
                    tracing::warn!(error = %err, "audit JSONL sink unavailable; events will only be counted");
                    core.write_errors.fetch_add(1, Ordering::Relaxed);
                    None
                }
            }
        }
        None => None,
    };
    while let Some(first) = rx.0.recv().await {
        let mut batch = vec![first];
        while let Ok(more) = rx.0.try_recv() {
            batch.push(more);
            if batch.len() >= 256 {
                break;
            }
        }
        let mut pending_ok = 0u64;
        for env in &batch {
            core.record_kind(env.event.kind());
            if let Some(f) = file.as_mut() {
                match serde_json::to_vec(env) {
                    Ok(mut line) => {
                        line.push(b'\n');
                        if f.write_all(&line).await.is_ok() {
                            pending_ok += 1;
                        } else {
                            core.write_errors.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    Err(_) => {
                        core.write_errors.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
        if let Some(f) = file.as_mut() {
            if f.flush().await.is_ok() {
                // Counted only once durable in the OS file, so observers that
                // poll `written` can immediately read the lines back.
                core.written.fetch_add(pending_ok, Ordering::Relaxed);
            } else {
                core.write_errors.fetch_add(pending_ok, Ordering::Relaxed);
            }
        }
    }
}
