//! Router builders and listener lifecycle for the public + admin servers.

use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, Request};
use axum::http::{HeaderName, HeaderValue};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{any, get, post};
use axum::{Extension, Router};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tower_http::services::{ServeDir, ServeFile};

use crate::admin;
use crate::api;
use crate::events::{self, ShutdownSignal};
use crate::state::AppState;

/// Max accepted request body (`POST /api/route`).
const MAX_BODY_BYTES: usize = 64 * 1024;

/// Attaches standard security response headers to every public response.
async fn security_headers(req: Request, next: Next) -> Response {
    let mut resp = next.run(req).await;
    let headers = resp.headers_mut();
    headers.insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        HeaderName::from_static("referrer-policy"),
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(
        HeaderName::from_static("x-frame-options"),
        HeaderValue::from_static("DENY"),
    );
    resp
}

/// Public router: `/livez`, `/readyz`, `/api/*`, optional SPA. Never serves `/admin/*`.
pub fn public_router(state: Arc<AppState>) -> Router {
    public_router_with_shutdown(state, ShutdownSignal::never().rx)
}

/// Public router wired with a shutdown signal so open SSE streams (`GET /api/events`)
/// terminate immediately on `SIGTERM` instead of hanging graceful shutdown.
pub fn public_router_with_shutdown(
    state: Arc<AppState>,
    shutdown_rx: watch::Receiver<bool>,
) -> Router {
    let spa_dir = state
        .config
        .web_dist
        .clone()
        .filter(|d| d.join("index.html").is_file());
    let router = Router::new()
        .route("/livez", get(api::livez))
        .route("/readyz", get(api::readyz))
        .route("/api/health", get(api::health))
        .route("/api/events", get(events::events))
        .route("/api/stations", get(api::stations))
        .route("/api/stations/nearby", get(api::stations_nearby))
        .route("/api/departures", get(api::departures))
        .route("/api/route", get(api::route_get).post(api::route_post))
        .route("/api/rt/refresh", post(api::rt_refresh))
        .route("/api/trip", get(api::trip))
        .route("/api/bottlenecks", get(api::bottlenecks))
        .route("/api", any(api::api_not_found))
        .route("/api/*rest", any(api::api_not_found))
        .layer(Extension(ShutdownSignal::new(shutdown_rx)))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(state);
    let router = match spa_dir {
        Some(dir) => {
            let index = dir.join("index.html");
            router.fallback_service(
                ServeDir::new(dir)
                    .append_index_html_on_directories(true)
                    .fallback(ServeFile::new(index)),
            )
        }
        None => router.fallback(api::no_spa),
    };
    router.layer(middleware::from_fn(security_headers))
}

/// Admin router: `/admin/*` and `/metrics` only (never `/api/*`).
pub fn admin_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/metrics", get(admin::metrics))
        .route("/admin/status", get(admin::status))
        .route("/admin/reload", post(admin::reload))
        .route("/admin/reload-model", post(admin::reload_model))
        .route("/admin/shadow-promote", post(admin::shadow_promote))
        .route("/admin/shadow-rollback", post(admin::shadow_rollback))
        .route("/admin/audit-stats", get(admin::audit_stats))
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            admin::require_admin,
        ))
        .with_state(state)
}

/// Running public (+ optional admin) servers.
pub struct ServerHandle {
    pub public_addr: SocketAddr,
    pub admin_addr: Option<SocketAddr>,
    shutdown: tokio::sync::watch::Sender<bool>,
    joins: Vec<JoinHandle<()>>,
}

impl ServerHandle {
    /// Requests graceful shutdown and waits for both servers.
    pub async fn shutdown(self) {
        let _ = self.shutdown.send(true);
        for j in self.joins {
            let _ = j.await;
        }
    }

    /// Waits until both servers exit (e.g. after external shutdown signal).
    pub async fn wait(self) {
        for j in self.joins {
            let _ = j.await;
        }
    }

    /// Triggers shutdown when `signal` completes.
    pub fn shutdown_on(&self, signal: impl Future<Output = ()> + Send + 'static) {
        let tx = self.shutdown.clone();
        tokio::spawn(async move {
            signal.await;
            let _ = tx.send(true);
        });
    }
}

async fn wait_shutdown(mut rx: tokio::sync::watch::Receiver<bool>) {
    let _ = rx.wait_for(|stop| *stop).await;
}

/// Binds and starts the public and (optionally) admin servers.
pub async fn spawn_servers(
    state: Arc<AppState>,
    public_bind: SocketAddr,
    admin_bind: Option<SocketAddr>,
) -> std::io::Result<ServerHandle> {
    let public_listener = TcpListener::bind(public_bind).await?;
    let public_addr = public_listener.local_addr()?;
    let admin_listener = match admin_bind {
        Some(addr) => {
            if !addr.ip().is_loopback() {
                let has_token = state
                    .config
                    .admin_token
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|t| !t.is_empty());
                if !has_token {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        format!(
                            "refusing to bind admin server on non-loopback address {addr} without RTR_ADMIN_TOKEN"
                        ),
                    ));
                }
                tracing::warn!(%addr, "admin bind is NOT loopback; bearer token gate enforced");
            }
            Some(TcpListener::bind(addr).await?)
        }
        None => None,
    };
    let admin_addr = admin_listener
        .as_ref()
        .map(TcpListener::local_addr)
        .transpose()?;

    let (tx, rx) = watch::channel(false);
    let mut joins = Vec::new();
    let public_app = public_router_with_shutdown(Arc::clone(&state), rx.clone());
    let rx_public = rx.clone();
    joins.push(tokio::spawn(async move {
        if let Err(err) = axum::serve(public_listener, public_app)
            .with_graceful_shutdown(wait_shutdown(rx_public))
            .await
        {
            tracing::error!(%err, "public server exited with error");
        }
    }));
    if let Some(listener) = admin_listener {
        let admin_app = admin_router(state);
        let rx_admin = rx;
        joins.push(tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, admin_app)
                .with_graceful_shutdown(wait_shutdown(rx_admin))
                .await
            {
                tracing::error!(%err, "admin server exited with error");
            }
        }));
    }
    Ok(ServerHandle {
        public_addr,
        admin_addr,
        shutdown: tx,
        joins,
    })
}
