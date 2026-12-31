use async_trait::async_trait;
use thiserror::Error;

use crate::search::models::{SearchRequest, SearchResponse};

/// Errors produced by web search providers.
#[derive(Debug, Error)]
pub enum SearchError {
    #[error("validation error: {0}")]
    Validation(String),

    #[error("search provider is not configured")]
    NotConfigured,

    #[error("search provider request timed out")]
    Timeout,

    #[error("search provider returned HTTP {status}: {message}")]
    UpstreamStatus { status: u16, message: String },

    #[error("search provider transport error: {0}")]
    Transport(String),

    #[error("search provider returned invalid response: {0}")]
    InvalidResponse(String),
}

/// Provider-agnostic interface for web search backends.
#[async_trait]
pub trait SearchProvider: Send + Sync {
    /// Executes a web search and returns normalized results.
    async fn search(&self, request: &SearchRequest) -> Result<SearchResponse, SearchError>;

    /// Returns the human-readable provider identifier for telemetry.
    fn provider_name(&self) -> &'static str {
        "unknown"
    }
}
