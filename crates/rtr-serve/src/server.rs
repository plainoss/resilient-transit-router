//! Router builders and listener lifecycle for the public + admin servers.

use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::middleware;
use axum::routing::{any, get, post};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tower_http::services::{ServeDir, ServeFile};

use crate::admin;
use crate::api;
use crate::state::AppState;

/// Max accepted request body (`POST /api/route`).
const MAX_BODY_BYTES: usize = 64 * 1024;

/// Public router: `/livez`, `/readyz`, `/api/*`, optional SPA. Never serves `/admin/*`.
pub fn public_router(state: Arc<AppState>) -> Router {
    let spa_dir = state
        .config
        .web_dist
        .clone()
        .filter(|d| d.join("index.html").is_file());
    let router = Router::new()
        .route("/livez", get(api::livez))
        .route("/readyz", get(api::readyz))
        .route("/api/health", get(api::health))
        .route("/api/stations", get(api::stations))
        .route("/api/route", get(api::route_get).post(api::route_post))
        .route("/api", any(api::api_not_found))
        .route("/api/*rest", any(api::api_not_found))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(state);
    match spa_dir {
        Some(dir) => {
            let index = dir.join("index.html");
            router.fallback_service(
                ServeDir::new(dir)
                    .append_index_html_on_directories(true)
                    .fallback(ServeFile::new(index)),
            )
        }
        None => router.fallback(api::no_spa),
    }
}

/// Admin router: `/admin/*` only (never `/api/*`).
pub fn admin_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/admin/status", get(admin::status))
        .route("/admin/reload", post(admin::reload))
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
                tracing::warn!(%addr, "admin bind is NOT loopback; admin routes are reachable over the network");
            }
            Some(TcpListener::bind(addr).await?)
        }
        None => None,
    };
    let admin_addr = admin_listener
        .as_ref()
        .map(TcpListener::local_addr)
        .transpose()?;

    let (tx, rx) = tokio::sync::watch::channel(false);
    let mut joins = Vec::new();
    let public_app = public_router(Arc::clone(&state));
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
