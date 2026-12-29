#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]
//! HTTP/JSON server (`--bind` default `127.0.0.1:8080`, admin
//! `ADMIN_BIND` default `127.0.0.1:8081`), `web-app/dist` SPA, `ReplayManifest`
//! response stamping, non-blocking audit bus, and the `[champion, challenger]`
//! shadow slots.
//!
//! # Architecture
//!
//! * [`World`] — three **independent** `ArcSwap`s (`Timetable`, `RtOverlay`,
//!   champion `ForecastSnapshot`); a request clones all three `Arc`s at entry
//!   ([`World::snapshot`]) and stamps their generation ids into the manifest.
//! * `/api/route` runs on the dedicated [`rtr_routing::RoutingPool`] through
//!   `spawn_blocking` behind a bounded semaphore (`503` + `Retry-After` when
//!   saturated). RT ingest/refresh is a separate latest-wins single-flight loop
//!   ([`refresh`]) that never shares the routing pool.
//! * No forecast quantile is ever fabricated: a missing/stale forecast surfaces
//!   as `forecast_availability` + `degraded_reason`, with `null` quantiles.

pub mod admin;
pub mod api;
pub mod audit;
pub mod config;
pub mod error;
pub mod events;
pub mod forecast;
pub mod horizon;
pub mod manifest;
pub mod planner_views;
pub mod query;
pub mod readiness;
pub mod refresh;
pub mod reload;
pub mod server;
pub mod shadow;
pub mod state;
pub mod world;

pub use rtr_core;
pub use rtr_ingest;
pub use rtr_routing;
pub use rtr_timetable;

pub use audit::{
    AuditBus, AuditEnvelope, AuditEvent, AuditReceiver, AuditStats, DEFAULT_AUDIT_CAPACITY,
};
pub use config::{
    ABSENT_HASH, CrossKeyTwin, DEFAULT_SERVICE_DAYS_AHEAD, HubTransferOverride,
    MAX_PLATFORM_LAYOUTS_BYTES, MAX_ROUTE_WINDOW_SEC, MAX_TRANSFER_TIMES_BYTES, MAX_TRANSFERS_CAP,
    ParametricTransferDefaults, STATIC_CONFIG_NAMES, ServeConfig, TransferTimesConfig,
    ZonePairTransfer, load_static_config_hashes, parse_hub_islands_json,
    parse_platform_layouts_json, parse_transfer_times_json, resolve_platform_layouts_path,
    resolve_transfer_times_path,
};
pub use error::{ApiError, ServeError};
pub use forecast::{ForecastSnapshot, resolve_live_anchor_step};
pub use horizon::{
    CachedHorizonDay, DEFAULT_HORIZON_CACHE_DAYS, HorizonStore, resolve_cluster_on_horizon,
};
pub use manifest::{REPLAY_MANIFEST_HEADER, StampedManifest};
pub use readiness::{Assessment, assess, assess_for_snapshot};
pub use refresh::{
    FileRtSource, RefreshLifecycle, RefreshOutcome, RefreshStats, RefreshTrigger, RtFrameObserver,
    RtFrameSource, refresh_once, refresh_once_with_observer, run_refresh_loop,
    run_refresh_loop_with_observer,
};
pub use reload::{
    ReloadReport, berlin_date, load_platform_layouts_for_state, needs_midnight_rollover,
    needs_midnight_rollover_with_horizon, reload_timetable, rolling_service_dates,
    spawn_horizon_load, summarize_service_dates,
};
pub use server::{ServerHandle, admin_router, public_router, spawn_servers};
pub use shadow::{ShadowForecastSlots, ShadowJob, ShadowOutcome, ShadowStats, compare_responses};
pub use state::{
    AppState, FutureForecastScorer, FutureTripTarget, ModelReloadReport, ModelReloader,
    ReloadSource, WorldUpdateObserver,
};
pub use world::{
    BottlenecksCacheKey, Generations, LiveSourceFreshness, LiveSourcesSnapshot,
    OpenBoardsPublishStats, OverlayCounts, PlatformLayoutsExtras, RuntimeObservability,
    RuntimeObservabilitySnapshot, SnapshotError, World, WorldEventSnapshot, WorldSnapshot,
};
