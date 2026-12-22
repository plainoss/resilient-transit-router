#![forbid(unsafe_code)]
//! Control/monolith-only Bronze + Silver Parquet archiver (`zstd-3`).
//!
//! `write_silver` accepts only `OpenPayload<T>`; `write_gated` accepts only
//! `GatedPayload<T>`. Completely excluded from `bins/rtr --features edge`.
//!
//! Stage 1 scaffold — full implementation lands in Stage 3.

pub use rtr_core;
