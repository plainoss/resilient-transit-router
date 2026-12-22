#![forbid(unsafe_code)]
// Every module in this crate parses untrusted files (bundles, manifests,
// SQLite pages, prediction dumps, health snapshots), so slice indexing is
// denied crate-wide; tests opt out locally.
#![deny(clippy::indexing_slicing)]
//! Library half of `rtr-cli`: offline ops tooling for the safe-Rust v2 port.
//!
//! - [`rtrm`]: `.rtrm` v2 pack / Ed25519 sign / verify / leak-check.
//! - [`eval`]: probabilistic metrics (CRPS, Brier, ROC-AUC, ECE, bootstrap CI).
//! - [`replay`]: `ReplayManifest` validation, file-hash verification, replay plan.
//! - [`sqlite`]: minimal read-only pure-safe-Rust SQLite file-format reader.
//! - [`import`]: one-shot `eval_audit.sqlite` → NDJSON exporter.
//! - [`ops`]: `/api/health` snapshot checks and schema dumps.

pub mod error;
pub mod eval;
pub mod import;
pub mod ops;
pub mod replay;
pub mod rtrm;
pub mod sqlite;
pub mod util;

pub use error::{CliError, CliResult};
