use async_trait::async_trait;
use thiserror::Error;

use crate::llm::models::{LlmEventStream, LlmRequest, LlmResponse};

/// Errors produced by LLM providers.
#[derive(Debug, Error)]
pub enum LlmError {
    #[error("LLM provider is not configured")]
    NotConfigured,

    #[error("LLM provider rejected credentials")]
    Unauthorized,

    #[error("LLM provider rate limit or quota exceeded")]
    RateLimited,

    #[error("LLM provider request timed out")]
    Timeout,

    #[error("LLM provider returned HTTP {status}")]
    UpstreamStatus { status: u16 },

    #[error("LLM provider transport error")]
    Transport,

    #[error("LLM provider returned invalid response: {0}")]
    InvalidResponse(String),
}

/// Provider-agnostic interface for LLM text generation.
#[async_trait]
pub trait LlmProvider: Send + Sync {
    /// Generates a stateless, non-streaming completion for the given request.
    async fn generate(&self, request: &LlmRequest) -> Result<LlmResponse, LlmError>;

    /// Generates a stateless, streaming completion for the given request.
    async fn generate_stream(&self, request: &LlmRequest) -> Result<LlmEventStream, LlmError>;

    /// Returns the configured model identifier.
    fn model_name(&self) -> &str;

    /// Returns the human-readable provider identifier for telemetry.
    fn provider_name(&self) -> &'static str {
        "unknown"
    }
}
