use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::config::SearchConfig;
use crate::search::models::{SearchDepth, SearchRequest, SearchResponse, SearchResult};
use crate::search::provider::{SearchError, SearchProvider};

/// Tavily web search provider backed by `reqwest::Client`.
#[derive(Clone)]
pub struct TavilyProvider {
    client: Client,
    api_key: Option<String>,
    base_url: String,
    timeout: Duration,
}

impl fmt::Debug for TavilyProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TavilyProvider")
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("base_url", &self.base_url)
            .field("timeout", &self.timeout)
            .finish()
    }
}

#[derive(Debug, Serialize)]
struct TavilySearchPayload<'a> {
    api_key: &'a str,
    query: &'a str,
    max_results: u8,
    search_depth: SearchDepth,
    include_answer: bool,
    include_raw_content: bool,
}

#[derive(Debug, Deserialize)]
struct TavilySearchApiResponse {
    query: Option<String>,
    #[serde(default)]
    results: Vec<TavilyResultItem>,
}

#[derive(Debug, Deserialize)]
struct TavilyResultItem {
    title: Option<String>,
    url: String,
    content: Option<String>,
    score: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct TavilyErrorPayload {
    detail: Option<TavilyErrorDetail>,
    error: Option<String>,
    message: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum TavilyErrorDetail {
    Text(String),
    Object { error: Option<String> },
}

impl TavilyProvider {
    /// Builds a `TavilyProvider` from `SearchConfig`.
    pub fn from_config(config: &SearchConfig) -> Result<Self, SearchError> {
        let timeout = Duration::from_secs(config.tavily_timeout_secs);
        let client = Client::builder()
            .timeout(timeout)
            .build()
            .map_err(|err| SearchError::Transport(err.to_string()))?;

        Ok(Self {
            client,
            api_key: config.tavily_api_key.clone(),
            base_url: config.tavily_base_url.trim_end_matches('/').to_string(),
            timeout,
        })
    }

    fn extract_error_message(body: &str) -> String {
        if let Ok(parsed) = serde_json::from_str::<TavilyErrorPayload>(body) {
            if let Some(detail) = parsed.detail {
                match detail {
                    TavilyErrorDetail::Text(text) if !text.trim().is_empty() => return text,
                    TavilyErrorDetail::Object { error: Some(text) } if !text.trim().is_empty() => {
                        return text;
                    }
                    _ => {}
                }
            }
            if let Some(err) = parsed.error.filter(|s| !s.trim().is_empty()) {
                return err;
            }
            if let Some(msg) = parsed.message.filter(|s| !s.trim().is_empty()) {
                return msg;
            }
        }
        "upstream search request failed".to_string()
    }
}

#[async_trait]
impl SearchProvider for TavilyProvider {
    async fn search(&self, request: &SearchRequest) -> Result<SearchResponse, SearchError> {
        let api_key = self
            .api_key
            .as_deref()
            .filter(|k| !k.trim().is_empty())
            .ok_or(SearchError::NotConfigured)?;

        let endpoint = format!("{}/search", self.base_url);
        let payload = TavilySearchPayload {
            api_key,
            query: &request.query,
            max_results: request.max_results,
            search_depth: request.search_depth,
            include_answer: request.include_answer,
            include_raw_content: request.include_raw_content,
        };

        let response = self
            .client
            .post(&endpoint)
            .json(&payload)
            .send()
            .await
            .map_err(|err| {
                if err.is_timeout() {
                    SearchError::Timeout
                } else {
                    SearchError::Transport("failed to reach Tavily search service".to_string())
                }
            })?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            let message = Self::extract_error_message(&body);
            return Err(SearchError::UpstreamStatus {
                status: status.as_u16(),
                message,
            });
        }

        let api_response: TavilySearchApiResponse = response
            .json()
            .await
            .map_err(|err| SearchError::InvalidResponse(err.to_string()))?;

        let results = api_response
            .results
            .into_iter()
            .map(|item| SearchResult {
                title: item.title.unwrap_or_default(),
                url: item.url,
                content: item.content.unwrap_or_default(),
                score: item.score.unwrap_or(0.0),
            })
            .collect();

        Ok(SearchResponse {
            query: api_response.query.unwrap_or_else(|| request.query.clone()),
            results,
        })
    }

    fn provider_name(&self) -> &'static str {
        "tavily"
    }
}

#[cfg(test)]
mod tests {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    fn test_config(base_url: String, api_key: Option<&str>, timeout_secs: u64) -> SearchConfig {
        SearchConfig {
            tavily_api_key: api_key.map(ToString::to_string),
            tavily_base_url: base_url,
            tavily_timeout_secs: timeout_secs,
            default_max_results: 5,
            max_results_limit: 20,
            default_search_depth: "basic".to_string(),
        }
    }

    #[tokio::test]
    async fn returns_normalized_results_on_success() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/search"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "query": "What is Rust programming language?",
                "results": [
                    {
                        "title": "The Rust Programming Language",
                        "url": "https://www.rust-lang.org/",
                        "content": "A language empowering everyone to build reliable and efficient software.",
                        "score": 0.98
                    }
                ]
            })))
            .mount(&server)
            .await;

        let provider =
            TavilyProvider::from_config(&test_config(server.uri(), Some("tvly-test-key"), 5))
                .expect("provider should build");
        let req = SearchRequest::new(
            "What is Rust programming language?",
            5,
            20,
            SearchDepth::Basic,
        )
        .expect("request should validate");

        let res = provider.search(&req).await.expect("search should succeed");
        assert_eq!(res.query, "What is Rust programming language?");
        assert_eq!(res.results.len(), 1);
        assert_eq!(res.results[0].title, "The Rust Programming Language");
        assert_eq!(res.results[0].url, "https://www.rust-lang.org/");
        assert!((res.results[0].score - 0.98).abs() < f64::EPSILON);
    }

    #[tokio::test]
    async fn handles_non_success_status_without_leaking_key() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/search"))
            .respond_with(ResponseTemplate::new(401).set_body_json(serde_json::json!({
                "detail": { "error": "Invalid API key" }
            })))
            .mount(&server)
            .await;

        let secret = "tvly-super-secret-999";
        let provider = TavilyProvider::from_config(&test_config(server.uri(), Some(secret), 5))
            .expect("provider should build");
        let req = SearchRequest::new("rust", 5, 20, SearchDepth::Basic).unwrap();

        let err = provider.search(&req).await.unwrap_err();
        let err_msg = err.to_string();
        assert!(matches!(
            err,
            SearchError::UpstreamStatus { status: 401, .. }
        ));
        assert!(!err_msg.contains(secret));
        assert!(!format!("{provider:?}").contains(secret));
    }

    #[tokio::test]
    async fn handles_request_timeout() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/search"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(2))
                    .set_body_json(serde_json::json!({ "results": [] })),
            )
            .mount(&server)
            .await;

        let provider =
            TavilyProvider::from_config(&test_config(server.uri(), Some("tvly-test-key"), 1))
                .expect("provider should build");
        let req = SearchRequest::new("rust", 5, 20, SearchDepth::Basic).unwrap();

        let err = provider.search(&req).await.unwrap_err();
        assert!(matches!(err, SearchError::Timeout));
    }

    #[tokio::test]
    async fn returns_not_configured_when_api_key_is_missing() {
        let provider =
            TavilyProvider::from_config(&test_config("https://api.tavily.com".into(), None, 5))
                .expect("provider should build");
        let req = SearchRequest::new("rust", 5, 20, SearchDepth::Basic).unwrap();

        let err = provider.search(&req).await.unwrap_err();
        assert!(matches!(err, SearchError::NotConfigured));
    }

    #[tokio::test]
    async fn handles_invalid_json_response() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/search"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not json"))
            .mount(&server)
            .await;

        let provider =
            TavilyProvider::from_config(&test_config(server.uri(), Some("tvly-test-key"), 5))
                .expect("provider should build");
        let req = SearchRequest::new("rust", 5, 20, SearchDepth::Basic).unwrap();

        let err = provider.search(&req).await.unwrap_err();
        assert!(matches!(err, SearchError::InvalidResponse(_)));
    }
}
