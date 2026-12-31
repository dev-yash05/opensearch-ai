use serde::{Deserialize, Serialize};

/// Provider-agnostic request sent to an `LlmProvider`.
#[derive(Debug, Clone, PartialEq)]
pub struct LlmRequest {
    pub system_instruction: String,
    pub prompt: String,
    pub max_output_tokens: u32,
    pub temperature: f32,
}

/// Optional token usage metadata returned by an LLM provider.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
    pub total_tokens: Option<u32>,
}

/// Normalized response returned by an `LlmProvider`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmResponse {
    pub text: String,
    pub model: String,
    pub usage: Option<TokenUsage>,
}
