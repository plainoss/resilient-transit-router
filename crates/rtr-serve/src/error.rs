//! Typed API error mapped to stable JSON error bodies and HTTP status codes.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use rtr_routing::RoutingError;
use serde::Serialize;

/// Errors surfaced by HTTP handlers.
#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    /// Malformed or semantically invalid request (always `400`).
    #[error("{0}")]
    BadRequest(String),
    /// Referenced entity (station, cluster) does not exist (`404`).
    #[error("{0}")]
    NotFound(String),
    /// Required data (timetable) is not loaded yet (`503`).
    #[error("{0}")]
    Unavailable(String),
    /// Route backpressure gate is saturated (`503` + `retry-after`).
    #[error("route capacity exhausted; retry shortly")]
    Overloaded,
    /// Admin endpoint rejected the caller (`401`).
    #[error("admin authorization required")]
    Unauthorized,
    /// Another reload is already running (`409`).
    #[error("{0}")]
    Conflict(String),
    /// Optional feature / hook is not configured (`501`).
    #[error("{0}")]
    NotImplemented(String),
    /// Unexpected internal failure (`500`); message is intentionally generic.
    #[error("{0}")]
    Internal(String),
}

#[derive(Serialize)]
struct ErrorBody<'a> {
    error: &'a str,
    message: String,
}

impl ApiError {
    pub const fn status(&self) -> StatusCode {
        match self {
            Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::Unavailable(_) | Self::Overloaded => StatusCode::SERVICE_UNAVAILABLE,
            Self::Unauthorized => StatusCode::UNAUTHORIZED,
            Self::Conflict(_) => StatusCode::CONFLICT,
            Self::NotImplemented(_) => StatusCode::NOT_IMPLEMENTED,
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    pub const fn code(&self) -> &'static str {
        match self {
            Self::BadRequest(_) => "invalid_query",
            Self::NotFound(_) => "not_found",
            Self::Unavailable(_) => "unavailable",
            Self::Overloaded => "overloaded",
            Self::Unauthorized => "unauthorized",
            Self::Conflict(_) => "conflict",
            Self::NotImplemented(_) => "not_implemented",
            Self::Internal(_) => "internal",
        }
    }
}

impl From<RoutingError> for ApiError {
    fn from(err: RoutingError) -> Self {
        match err {
            RoutingError::InvalidQuery(_) | RoutingError::Core(_) => {
                Self::BadRequest(err.to_string())
            }
            RoutingError::UnknownOriginCluster(_) | RoutingError::UnknownDestinationCluster(_) => {
                Self::NotFound(err.to_string())
            }
            other => Self::Internal(other.to_string()),
        }
    }
}

impl From<rtr_core::RtrError> for ApiError {
    fn from(err: rtr_core::RtrError) -> Self {
        Self::BadRequest(err.to_string())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = self.status();
        let body = ErrorBody {
            error: self.code(),
            message: self.to_string(),
        };
        let mut resp = (status, Json(body)).into_response();
        if matches!(self, Self::Overloaded) {
            resp.headers_mut().insert(
                axum::http::header::RETRY_AFTER,
                axum::http::HeaderValue::from_static("1"),
            );
        }
        resp
    }
}

/// Startup / wiring errors for [`crate::AppState`] and servers.
#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    #[error("routing pool: {0}")]
    Pool(String),
    #[error("ingest: {0}")]
    Ingest(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("config: {0}")]
    Config(String),
}
