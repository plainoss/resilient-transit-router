use thiserror::Error;

/// Errors returned by `rtr-routing` query execution, configuration loading, or
/// oracle fixture parsing.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum RoutingError {
    #[error("invalid query: {0}")]
    InvalidQuery(String),

    #[error("core invariant error: {0}")]
    Core(#[from] rtr_core::RtrError),

    #[error("unknown origin cluster: {0}")]
    UnknownOriginCluster(String),

    #[error("unknown destination cluster: {0}")]
    UnknownDestinationCluster(String),

    #[error("routing thread pool error: {0}")]
    ThreadPool(String),

    #[error("calendar parse error: {0}")]
    Calendar(String),

    #[error("oracle fixture error: {0}")]
    Oracle(String),
}

pub type Result<T> = std::result::Result<T, RoutingError>;
