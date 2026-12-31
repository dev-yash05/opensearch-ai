use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use thiserror::Error;

use crate::answer::AnswerError;
use crate::llm::LlmError;
use crate::search::SearchError;

/// Unified application error type converted into structured JSON HTTP responses.
#[derive(Debug, Error)]
pub enum AppError {
    #[error("bad request: {0}")]
    BadRequest(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("unprocessable entity: {0}")]
    UnprocessableEntity(String),

    #[error("too many requests: {0}")]
    TooManyRequests(String),

    #[error("service unavailable: {0}")]
    ServiceUnavailable(String),

    #[error("bad gateway: {detail}")]
    BadGateway {
        client_message: &'static str,
        detail: String,
    },

    #[error("gateway timeout: {0}")]
    GatewayTimeout(String),

    #[error("internal server error: {0}")]
    Internal(String),
}

#[derive(Debug, Serialize)]
struct ErrorEnvelope {
    error: ErrorBody,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    code: &'static str,
    message: String,
}

impl AppError {
    /// Converts `AppError` into `(StatusCode, error_code, client_safe_message)`.
    pub fn into_status_code_and_message(&self) -> (StatusCode, &'static str, String) {
        self.status_and_code()
    }

    fn status_and_code(&self) -> (StatusCode, &'static str, String) {
        match self {
            Self::BadRequest(msg) => (StatusCode::BAD_REQUEST, "bad_request", msg.clone()),
            Self::NotFound(msg) => (StatusCode::NOT_FOUND, "not_found", msg.clone()),
            Self::UnprocessableEntity(msg) => (
                StatusCode::UNPROCESSABLE_ENTITY,
                "unprocessable_entity",
                msg.clone(),
            ),
            Self::TooManyRequests(msg) => {
                (StatusCode::TOO_MANY_REQUESTS, "rate_limited", msg.clone())
            }
            Self::ServiceUnavailable(msg) => (
                StatusCode::SERVICE_UNAVAILABLE,
                "service_unavailable",
                msg.clone(),
            ),
            Self::BadGateway {
                client_message,
                detail,
            } => {
                tracing::error!(error = %detail, client_message, "upstream gateway error");
                (
                    StatusCode::BAD_GATEWAY,
                    "bad_gateway",
                    (*client_message).to_string(),
                )
            }
            Self::GatewayTimeout(msg) => {
                tracing::warn!(error = %msg, "upstream request timed out");
                (StatusCode::GATEWAY_TIMEOUT, "gateway_timeout", msg.clone())
            }
            Self::Internal(internal_msg) => {
                tracing::error!(error = %internal_msg, "internal server error");
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal_error",
                    "an unexpected error occurred".to_string(),
                )
            }
        }
    }
}

impl From<SearchError> for AppError {
    fn from(err: SearchError) -> Self {
        match err {
            SearchError::Validation(msg) => Self::BadRequest(msg),
            SearchError::NotConfigured => {
                Self::ServiceUnavailable("web search provider is not configured".to_string())
            }
            SearchError::Timeout => {
                Self::GatewayTimeout("search provider request timed out".to_string())
            }
            SearchError::UpstreamStatus { status, message } => Self::BadGateway {
                client_message: "search provider request failed",
                detail: format!("status={status}, message={message}"),
            },
            SearchError::Transport(msg) | SearchError::InvalidResponse(msg) => Self::BadGateway {
                client_message: "search provider request failed",
                detail: msg,
            },
        }
    }
}

impl From<LlmError> for AppError {
    fn from(err: LlmError) -> Self {
        match err {
            LlmError::NotConfigured => {
                Self::ServiceUnavailable("LLM provider is not configured".to_string())
            }
            LlmError::Unauthorized => {
                tracing::error!("LLM provider authentication failed");
                Self::ServiceUnavailable("LLM provider authentication is invalid".to_string())
            }
            LlmError::RateLimited => {
                Self::TooManyRequests("LLM provider rate limit or quota exceeded".to_string())
            }
            LlmError::Timeout => Self::GatewayTimeout("LLM provider request timed out".to_string()),
            LlmError::UpstreamStatus { status } => Self::BadGateway {
                client_message: "LLM provider request failed",
                detail: format!("LLM upstream status={status}"),
            },
            LlmError::Transport => Self::BadGateway {
                client_message: "LLM provider request failed",
                detail: "LLM transport error".to_string(),
            },
            LlmError::InvalidResponse(msg) => Self::BadGateway {
                client_message: "LLM provider request failed",
                detail: msg,
            },
        }
    }
}

impl From<AnswerError> for AppError {
    fn from(err: AnswerError) -> Self {
        match err {
            AnswerError::Validation(msg) => Self::BadRequest(msg),
            AnswerError::Search(search_err) => Self::from(search_err),
            AnswerError::NoSearchResults => {
                Self::UnprocessableEntity("no search results found to ground an answer".to_string())
            }
            AnswerError::Llm(llm_err) => Self::from(llm_err),
            AnswerError::InvalidCitations(ids) => Self::BadGateway {
                client_message: "generated answer failed citation validation",
                detail: format!("generated answer referenced unknown citations: {ids:?}"),
            },
            AnswerError::MalformedCitations(group) => Self::BadGateway {
                client_message: "generated answer failed citation validation",
                detail: format!("generated answer contained malformed citation group: {group}"),
            },
        }
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let (status, code, message) = self.status_and_code();
        let body = ErrorEnvelope {
            error: ErrorBody { code, message },
        };
        (status, Json(body)).into_response()
    }
}

#[cfg(test)]
mod tests {
    use http_body_util::BodyExt;

    use super::*;

    async fn response_json(err: AppError) -> (StatusCode, serde_json::Value) {
        let response = err.into_response();
        let status = response.status();
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("body should collect")
            .to_bytes();
        let json: serde_json::Value =
            serde_json::from_slice(&bytes).expect("body should be valid JSON");
        (status, json)
    }

    #[tokio::test]
    async fn bad_request_serializes_with_400() {
        let (status, json) = response_json(AppError::BadRequest("missing query".into())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json["error"]["code"], "bad_request");
        assert_eq!(json["error"]["message"], "missing query");
    }

    #[tokio::test]
    async fn not_found_serializes_with_404() {
        let (status, json) = response_json(AppError::NotFound("route not found".into())).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(json["error"]["code"], "not_found");
        assert_eq!(json["error"]["message"], "route not found");
    }

    #[tokio::test]
    async fn internal_error_hides_internal_details() {
        let (status, json) = response_json(AppError::Internal("db password mismatch".into())).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(json["error"]["code"], "internal_error");
        assert_eq!(json["error"]["message"], "an unexpected error occurred");
    }

    #[tokio::test]
    async fn search_and_llm_timeouts_produce_distinguishable_messages() {
        let (search_status, search_json) =
            response_json(AppError::from(SearchError::Timeout)).await;
        let (llm_status, llm_json) = response_json(AppError::from(LlmError::Timeout)).await;

        assert_eq!(search_status, StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(llm_status, StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(
            search_json["error"]["message"],
            "search provider request timed out"
        );
        assert_eq!(
            llm_json["error"]["message"],
            "LLM provider request timed out"
        );
        assert_ne!(
            search_json["error"]["message"],
            llm_json["error"]["message"]
        );
    }
}
