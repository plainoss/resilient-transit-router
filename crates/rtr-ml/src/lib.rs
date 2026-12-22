#![forbid(unsafe_code)]
//! `.rtrm` v2 container loader, CSR feature builder, pure-Rust tiled inference,
//! Hurdle-MoLN (`f64`) / cancel scoring, and hourly CRC32C causal WAL.

pub mod container;
pub mod engine;
pub mod error;
pub mod gemm;
pub mod simd;
pub mod wal;

pub use container::{
    BlockWeights, LoadedWeights, ModelSpec, RtrmBundle, load_rtrm_v2, pack_rtrm_v2,
    parse_signing_key, parse_verifying_key,
};
pub use engine::{
    DEFAULT_MAX_PCORES, HURDLE_DELTA_F64, HURDLE_T_MAX_F64, KTILE, LatestWinsTrigger, RtrmEngine,
    RtrmInputs, RtrmOutputs, TILED_NODE_THRESHOLD, activation_workspace_bytes, moln_cdf_f64,
    moln_mean_f64, moln_quantile_f64, normal_cdf_f64,
};
pub use error::{MlError, Result};
pub use gemm::{BlockedGemm, FaerGemm, Gemm};
pub use rtr_core;
pub use wal::{
    CalibRecord, CancelCalibRecord, CancelCalibrator, CausalRecalibrator,
    DEFAULT_MIN_RECALIB_SAMPLES, HourlyWal, MAX_CANCEL_DELTA_LOGIT, MAX_DELAY_OFFSET_MIN,
    MAX_RETENTION_HOURS, MIN_RETENTION_HOURS, RECALIB_TAU_EFF, RecoveryStats, apply_cancel_prob,
    replay_wal_dir, safe_logit, sigmoid,
};
