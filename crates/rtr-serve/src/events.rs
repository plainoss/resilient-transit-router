//! Server-Sent Events (`GET /api/events`) for low-latency live world invalidations.
//!
//! Uses a bounded `Semaphore` admission cap (`503` + `Retry-After: 5`), a
//! `tokio::sync::watch` source channel with 250ms trailing coalescing, 20s
//! `: ping` keepalives, anti-buffering headers, and a shutdown `select!` so
//! `SIGTERM` terminates open streams in `<100ms`.

use std::convert::Infallible;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};
use std::time::Duration;

use axum::Extension;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_core::Stream;
use tokio::sync::{OwnedSemaphorePermit, mpsc, watch};

use crate::state::AppState;
use crate::world::WorldEventSnapshot;

/// Keepalive comment interval to detect half-open mobile/proxy sockets.
pub const SSE_PING_INTERVAL: Duration = Duration::from_secs(20);
/// Trailing coalesce window so bursty multi-source publishes emit one SSE frame.
pub const SSE_COALESCE_WINDOW: Duration = Duration::from_millis(250);

/// Shutdown signal receiver injected via router `Extension` layer.
#[derive(Clone)]
pub struct ShutdownSignal {
    pub rx: watch::Receiver<bool>,
}

impl ShutdownSignal {
    pub fn new(rx: watch::Receiver<bool>) -> Self {
        Self { rx }
    }

    /// Creates a signal that never fires (for tests/routers without lifecycle handle).
    pub fn never() -> Self {
        static NEVER_STOP: OnceLock<watch::Sender<bool>> = OnceLock::new();
        let tx = NEVER_STOP.get_or_init(|| watch::channel(false).0);
        Self { rx: tx.subscribe() }
    }
}

struct SseStream {
    rx: mpsc::Receiver<Bytes>,
    _permit: OwnedSemaphorePermit,
}

impl Stream for SseStream {
    type Item = Result<Bytes, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(chunk)) => Poll::Ready(Some(Ok(chunk))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

fn format_world_frame(snap: &WorldEventSnapshot) -> Bytes {
    let json = serde_json::to_string(snap).unwrap_or_else(|_| "{}".to_string());
    let mut out = String::with_capacity(json.len() + 24);
    out.push_str("event: world\ndata: ");
    out.push_str(&json);
    out.push_str("\n\n");
    Bytes::from(out)
}

async fn wait_stop(rx: &mut watch::Receiver<bool>) {
    while !*rx.borrow_and_update() {
        if rx.changed().await.is_err() {
            return;
        }
    }
}

fn try_send_frame(tx: &mpsc::Sender<Bytes>, frame: Bytes) -> bool {
    tx.try_send(frame).is_ok()
}

/// `GET /api/events` — SSE stream of license-clean `WorldEventSnapshot` updates.
pub async fn events(
    State(state): State<Arc<AppState>>,
    shutdown: Option<Extension<ShutdownSignal>>,
) -> Response {
    let permit = match Arc::clone(&state.sse_gate).try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            state
                .counters
                .sse_rejected
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut resp = (
                StatusCode::SERVICE_UNAVAILABLE,
                [
                    (header::RETRY_AFTER, "5"),
                    (header::CACHE_CONTROL, "no-store"),
                ],
                "too many event streams",
            )
                .into_response();
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            );
            return resp;
        }
    };

    // Ensure the initial snapshot reflects current wall-clock readiness/source state.
    state.emit_world_event();
    let mut world_rx = state.subscribe_world_events();
    let mut stop_rx = shutdown
        .map(|Extension(s)| s.rx)
        .unwrap_or_else(|| ShutdownSignal::never().rx);

    let (tx, rx) = mpsc::channel::<Bytes>(8);
    let initial = world_rx.borrow_and_update().clone();
    tokio::spawn(async move {
        if *stop_rx.borrow() {
            return;
        }
        if !try_send_frame(&tx, format_world_frame(&initial)) {
            return;
        }

        let mut last_sent = initial;
        let mut ping = tokio::time::interval(SSE_PING_INTERVAL);
        ping.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // Consume the immediate first tick so we wait a full interval before first ping.
        ping.tick().await;

        loop {
            tokio::select! {
                biased;
                () = wait_stop(&mut stop_rx) => {
                    break;
                }
                () = tx.closed() => {
                    break;
                }
                changed = world_rx.changed() => {
                    if changed.is_err() {
                        break;
                    }
                    // Trailing coalesce window: collapse rapid bursts into a single frame.
                    tokio::select! {
                        biased;
                        () = wait_stop(&mut stop_rx) => break,
                        () = tx.closed() => break,
                        () = tokio::time::sleep(SSE_COALESCE_WINDOW) => {}
                    }
                    let snap = world_rx.borrow_and_update().clone();
                    if snap.semantically_equal(&last_sent) {
                        continue;
                    }
                    if !try_send_frame(&tx, format_world_frame(&snap)) {
                        break;
                    }
                    last_sent = snap;
                }
                _ = ping.tick() => {
                    if !try_send_frame(&tx, Bytes::from_static(b": ping\n\n")) {
                        break;
                    }
                }
            }
        }
    });

    let stream = SseStream {
        rx,
        _permit: permit,
    };
    let mut resp = Response::new(Body::from_stream(stream));
    *resp.status_mut() = StatusCode::OK;
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache, no-transform"),
    );
    headers.insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_send_frame_disconnects_when_buffer_is_full() {
        let (tx, _rx) = mpsc::channel::<Bytes>(1);
        assert!(try_send_frame(&tx, Bytes::from_static(b": ping\n\n")));
        // Full channel must immediately return false instead of blocking and holding a permit.
        assert!(!try_send_frame(&tx, Bytes::from_static(b": ping\n\n")));
    }
}
