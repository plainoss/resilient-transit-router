//! Error type shared by every `rtr-cli` subcommand.

use std::path::Path;

use crate::sqlite::SqliteError;

/// Result alias for `rtr-cli` library functions.
pub type CliResult<T> = std::result::Result<T, CliError>;

/// Errors surfaced by `rtr-cli`. Messages never contain key material.
#[derive(Debug, thiserror::Error)]
pub enum CliError {
    #[error("I/O error on {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid input: {0}")]
    Invalid(String),
    #[error(transparent)]
    Core(#[from] rtr_core::RtrError),
    #[error("JSON error: {0}")]
    Json(String),
    #[error("CSV error: {0}")]
    Csv(String),
    #[error("sqlite reader: {0}")]
    Sqlite(#[from] SqliteError),
    #[error("signing key error: {0}")]
    Key(String),
    #[error("signature verification failed: {0}")]
    Signature(String),
    #[error("verification failed: {0}")]
    Verify(String),
}

impl CliError {
    pub fn io(path: &Path, source: std::io::Error) -> Self {
        Self::Io {
            path: path.display().to_string(),
            source,
        }
    }

    pub fn invalid(msg: impl Into<String>) -> Self {
        Self::Invalid(msg.into())
    }
}

impl From<serde_json::Error> for CliError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e.to_string())
    }
}

impl From<csv::Error> for CliError {
    fn from(e: csv::Error) -> Self {
        Self::Csv(e.to_string())
    }
}
