use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::config::GeminiConfig;
use crate::llm::models::{LlmRequest, LlmResponse, TokenUsage};
use crate::llm::provider::{LlmError, LlmProvider};

const GEMINI_API_REVISION: &str = "2026-05-20";

/// Google Gemini provider using the official Interactions REST API.
#[derive(Clone)]
pub struct GeminiProvider {
    client: Client,
    api_key: Option<String>,
    model: String,
    base_url: String,
    timeout: Duration,
}

impl fmt::Debug for GeminiProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiProvider")
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .field("timeout", &self.timeout)
            .finish()
    }
}

#[derive(Debug, Serialize)]
struct GeminiInteractionRequest<'a> {
    model: &'a str,
    system_instruction: &'a str,
    input: &'a str,
    store: bool,
    stream: bool,
    generation_config: GeminiGenerationConfig,
}

#[derive(Debug, Serialize)]
struct GeminiGenerationConfig {
    temperature: f32,
    max_output_tokens: u32,
}

#[derive(Debug, Deserialize)]
struct GeminiInteractionResponse {
    model: Option<String>,
    status: Option<String>,
    #[serde(default)]
    steps: Vec<GeminiOutputBlock>,
    #[serde(default)]
    outputs: Vec<GeminiOutputBlock>,
    usage: Option<GeminiUsage>,
    usage_metadata: Option<GeminiUsage>,
}

#[derive(Debug, Deserialize)]
struct GeminiOutputBlock {
    #[serde(rename = "type")]
    block_type: Option<String>,
    text: Option<String>,
    content: Option<GeminiContent>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum GeminiContent {
    Blocks(Vec<GeminiContentPart>),
    Parts {
        #[serde(default)]
        parts: Vec<GeminiContentPart>,
    },
}

#[derive(Debug, Deserialize)]
struct GeminiContentPart {
    #[serde(rename = "type")]
    part_type: Option<String>,
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GeminiUsage {
    total_input_tokens: Option<u32>,
    total_output_tokens: Option<u32>,
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
    total_tokens: Option<u32>,
    prompt_token_count: Option<u32>,
    candidates_token_count: Option<u32>,
    total_token_count: Option<u32>,
}

impl GeminiProvider {
    /// Builds a `GeminiProvider` from `GeminiConfig`.
    pub fn from_config(config: &GeminiConfig) -> Result<Self, LlmError> {
        let timeout = Duration::from_secs(config.timeout_secs);
        let client = Client::builder()
            .timeout(timeout)
            .build()
            .map_err(|_| LlmError::Transport)?;

        Ok(Self {
            client,
            api_key: config.api_key.clone(),
            model: config.model.clone(),
            base_url: config.base_url.trim_end_matches('/').to_string(),
            timeout,
        })
    }

    fn extract_text(blocks: &[GeminiOutputBlock]) -> Option<String> {
        let mut chunks = Vec::new();

        for block in blocks {
            // Only extract from user-facing text/model_output blocks; skip thought/reasoning steps.
            if let Some(kind) = block.block_type.as_deref()
                && kind != "text"
                && kind != "model_output"
            {
                continue;
            }

            if let Some(text) = block.text.as_deref().map(str::trim)
                && !text.is_empty()
            {
                chunks.push(text.to_string());
                continue;
            }

            if let Some(content) = &block.content {
                let parts = match content {
                    GeminiContent::Blocks(items) => items.as_slice(),
                    GeminiContent::Parts { parts } => parts.as_slice(),
                };
                for part in parts {
                    if let Some(kind) = part.part_type.as_deref()
                        && kind != "text"
                    {
                        continue;
                    }
                    if let Some(text) = part.text.as_deref().map(str::trim)
                        && !text.is_empty()
                    {
                        chunks.push(text.to_string());
                    }
                }
            }
        }

        if chunks.is_empty() {
            None
        } else {
            Some(chunks.join("\n"))
        }
    }

    fn map_usage(usage: Option<GeminiUsage>) -> Option<TokenUsage> {
        let u = usage?;
        let input_tokens = u
            .total_input_tokens
            .or(u.input_tokens)
            .or(u.prompt_token_count);
        let output_tokens = u
            .total_output_tokens
            .or(u.output_tokens)
            .or(u.candidates_token_count);
        let total_tokens = u.total_tokens.or(u.total_token_count);
        if input_tokens.is_none() && output_tokens.is_none() && total_tokens.is_none() {
            None
        } else {
            Some(TokenUsage {
                input_tokens,
                output_tokens,
                total_tokens,
            })
        }
    }
}

#[async_trait]
impl LlmProvider for GeminiProvider {
    async fn generate(&self, request: &LlmRequest) -> Result<LlmResponse, LlmError> {
        let api_key = self
            .api_key
            .as_deref()
            .filter(|k| !k.trim().is_empty())
            .ok_or(LlmError::NotConfigured)?;

        let endpoint = format!("{}/v1beta/interactions", self.base_url);
        let payload = GeminiInteractionRequest {
            model: &self.model,
            system_instruction: &request.system_instruction,
            input: &request.prompt,
            store: false,
            stream: false,
            generation_config: GeminiGenerationConfig {
                temperature: request.temperature,
                max_output_tokens: request.max_output_tokens,
            },
        };

        let response = self
            .client
            .post(&endpoint)
            .header("x-goog-api-key", api_key)
            .header("Api-Revision", GEMINI_API_REVISION)
            .json(&payload)
            .send()
            .await
            .map_err(|err| {
                if err.is_timeout() {
                    tracing::warn!(
                        provider = "gemini",
                        model = %self.model,
                        category = "timeout",
                        "Gemini Interactions API request timed out"
                    );
                    LlmError::Timeout
                } else {
                    tracing::error!(
                        provider = "gemini",
                        model = %self.model,
                        category = "transport_error",
                        "Gemini Interactions API transport error"
                    );
                    LlmError::Transport
                }
            })?;

        let status = response.status();
        if !status.is_success() {
            let code = status.as_u16();
            let category = match code {
                401 | 403 => "unauthorized",
                429 => "rate_limited",
                _ => "upstream_http_error",
            };
            tracing::warn!(
                provider = "gemini",
                model = %self.model,
                status = code,
                category,
                "Gemini Interactions API returned non-success status"
            );
            return match code {
                401 | 403 => Err(LlmError::Unauthorized),
                429 => Err(LlmError::RateLimited),
                code => Err(LlmError::UpstreamStatus { status: code }),
            };
        }

        let api_response: GeminiInteractionResponse = response.json().await.map_err(|err| {
            tracing::error!(
                provider = "gemini",
                model = %self.model,
                category = "response_decode_error",
                "failed to decode Gemini Interactions API response"
            );
            LlmError::InvalidResponse(err.to_string())
        })?;

        let text = Self::extract_text(&api_response.steps)
            .or_else(|| Self::extract_text(&api_response.outputs))
            .ok_or_else(|| {
                tracing::error!(
                    provider = "gemini",
                    model = %self.model,
                    category = "empty_output",
                    interaction_status = api_response.status.as_deref().unwrap_or("unknown"),
                    step_count = api_response.steps.len(),
                    output_count = api_response.outputs.len(),
                    "Gemini Interactions API response contained no text output"
                );
                LlmError::InvalidResponse("response contained no text output".to_string())
            })?;

        let usage = Self::map_usage(api_response.usage.or(api_response.usage_metadata));

        Ok(LlmResponse {
            text,
            model: api_response.model.unwrap_or_else(|| self.model.clone()),
            usage,
        })
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn provider_name(&self) -> &'static str {
        "gemini"
    }
}

#[cfg(test)]
mod tests {
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    fn test_config(base_url: String, api_key: Option<&str>, timeout_secs: u64) -> GeminiConfig {
        GeminiConfig {
            api_key: api_key.map(ToString::to_string),
            model: "gemini-2.5-flash".to_string(),
            base_url,
            timeout_secs,
        }
    }

    fn sample_request() -> LlmRequest {
        LlmRequest {
            system_instruction: "Answer using only sources.".to_string(),
            prompt: "What is Rust?".to_string(),
            max_output_tokens: 512,
            temperature: 0.2,
        }
    }

    #[tokio::test]
    async fn generates_answer_and_ignores_thought_blocks() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/interactions"))
            .and(header("x-goog-api-key", "test-gemini-key"))
            .and(header("Api-Revision", "2026-05-20"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "inter-123",
                "status": "completed",
                "model": "gemini-3.5-flash-lite",
                "steps": [
                    {
                        "type": "thought",
                        "signature": "opaque-thought-signature-xyz",
                        "content": [{ "type": "thought", "text": "internal reasoning should not leak" }]
                    },
                    {
                        "type": "model_output",
                        "content": [
                            { "type": "text", "text": "Rust is a systems programming language [S1]." }
                        ]
                    }
                ],
                "usage": {
                    "total_input_tokens": 100,
                    "total_output_tokens": 20,
                    "total_tokens": 120
                }
            })))
            .mount(&server)
            .await;

        let provider =
            GeminiProvider::from_config(&test_config(server.uri(), Some("test-gemini-key"), 5))
                .expect("provider should build");

        let resp = provider
            .generate(&sample_request())
            .await
            .expect("generation should succeed");

        assert_eq!(resp.text, "Rust is a systems programming language [S1].");
        assert!(!resp.text.contains("internal reasoning"));
        assert!(!resp.text.contains("opaque-thought-signature"));
        assert_eq!(resp.model, "gemini-3.5-flash-lite");
        assert_eq!(
            resp.usage,
            Some(TokenUsage {
                input_tokens: Some(100),
                output_tokens: Some(20),
                total_tokens: Some(120),
            })
        );
    }

    #[tokio::test]
    async fn returns_not_configured_when_api_key_is_missing() {
        let provider = GeminiProvider::from_config(&test_config(
            "https://generativelanguage.googleapis.com".into(),
            None,
            5,
        ))
        .expect("provider should build");

        let err = provider.generate(&sample_request()).await.unwrap_err();
        assert!(matches!(err, LlmError::NotConfigured));
    }

    #[tokio::test]
    async fn maps_unauthorized_without_leaking_key() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/interactions"))
            .respond_with(ResponseTemplate::new(401).set_body_string("invalid key secret-999"))
            .mount(&server)
            .await;

        let secret = "AIza-super-secret-999";
        let provider = GeminiProvider::from_config(&test_config(server.uri(), Some(secret), 5))
            .expect("provider should build");

        let err = provider.generate(&sample_request()).await.unwrap_err();
        assert!(matches!(err, LlmError::Unauthorized));
        assert!(!err.to_string().contains(secret));
        assert!(!format!("{provider:?}").contains(secret));
    }

    #[tokio::test]
    async fn maps_rate_limit_429() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/interactions"))
            .respond_with(ResponseTemplate::new(429))
            .mount(&server)
            .await;

        let provider = GeminiProvider::from_config(&test_config(server.uri(), Some("test-key"), 5))
            .expect("provider should build");

        let err = provider.generate(&sample_request()).await.unwrap_err();
        assert!(matches!(err, LlmError::RateLimited));
    }

    #[tokio::test]
    async fn handles_request_timeout() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/interactions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(2))
                    .set_body_json(serde_json::json!({ "outputs": [] })),
            )
            .mount(&server)
            .await;

        let provider = GeminiProvider::from_config(&test_config(server.uri(), Some("test-key"), 1))
            .expect("provider should build");

        let err = provider.generate(&sample_request()).await.unwrap_err();
        assert!(matches!(err, LlmError::Timeout));
    }

    #[tokio::test]
    async fn rejects_empty_text_outputs() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/interactions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "outputs": []
            })))
            .mount(&server)
            .await;

        let provider = GeminiProvider::from_config(&test_config(server.uri(), Some("test-key"), 5))
            .expect("provider should build");

        let err = provider.generate(&sample_request()).await.unwrap_err();
        assert!(matches!(err, LlmError::InvalidResponse(_)));
    }

    #[tokio::test]
    async fn distinguishes_upstream_http_500_from_decode_error() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/interactions"))
            .respond_with(ResponseTemplate::new(500).set_body_string("internal error"))
            .mount(&server)
            .await;

        let provider = GeminiProvider::from_config(&test_config(server.uri(), Some("test-key"), 5))
            .expect("provider should build");

        let err = provider.generate(&sample_request()).await.unwrap_err();
        assert!(matches!(err, LlmError::UpstreamStatus { status: 500 }));
    }
}
