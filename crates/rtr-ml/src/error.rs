use thiserror::Error;

/// Unified error type for `rtr-ml` loading, inference, and causal WAL operations.
#[derive(Debug, Error)]
pub enum MlError {
    #[error("core invariant error: {0}")]
    Core(#[from] rtr_core::RtrError),

    #[error("invalid .rtrm v2 bundle: {0}")]
    Container(String),

    #[error("Ed25519 signature verification failed: {0}")]
    Signature(String),

    #[error("invalid model specification: {0}")]
    Spec(String),

    #[error("invalid inference input: {0}")]
    Input(String),

    #[error("WAL error: {0}")]
    Wal(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("integer overflow in {0}")]
    Overflow(&'static str),
}

pub type Result<T> = std::result::Result<T, MlError>;
