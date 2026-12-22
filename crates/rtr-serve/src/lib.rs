#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]
//! HTTP/JSON server (`:8080` + `ADMIN_BIND=127.0.0.1:8081`), `web-app/dist` SPA,
//! `ReplayManifest` response stamping, audit bus, and `[champion, challenger]` shadow runner.
//!
//! Stage 1 scaffold — full implementation lands in Stage 5.

pub use rtr_core;
pub use rtr_routing;
pub use rtr_timetable;
