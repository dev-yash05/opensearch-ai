use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use http_body_util::BodyExt;
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use opensearch_ai_backend::app::{AppState, build_router};
use opensearch_ai_backend::config::{AppConfig, AppEnv, GeminiConfig, SearchConfig};
use opensearch_ai_backend::search::{
    SearchError, SearchProvider, SearchRequest, SearchResponse, SearchResult, TavilyProvider,
};

struct StubSearchProvider {
    result: Result<SearchResponse, fn() -> SearchError>,
}

#[async_trait]
impl SearchProvider for StubSearchProvider {
    async fn search(&self, request: &SearchRequest) -> Result<SearchResponse, SearchError> {
        match &self.result {
            Ok(resp) => {
                let mut cloned = resp.clone();
                cloned.query = request.query.clone();
                Ok(cloned)
            }
            Err(err_fn) => Err(err_fn()),
        }
    }
}

fn base_config() -> AppConfig {
    AppConfig {
        host: IpAddr::V4(Ipv4Addr::LOCALHOST),
        port: 8080,
        env: AppEnv::Development,
        search: SearchConfig::default(),
        gemini: GeminiConfig::default(),
    }
}

async fn send_search(
    app: axum::Router,
    body: serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    let response = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/search/web")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .expect("request should build"),
        )
        .await
        .expect("request should succeed");

    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body should collect")
        .to_bytes();
    let json: serde_json::Value =
        serde_json::from_slice(&bytes).expect("response should be valid JSON");
    (status, json)
}

#[tokio::test]
async fn search_web_returns_normalized_results_with_wiremock_tavily() {
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/search"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "query": "What is Rust programming language?",
            "results": [
                {
                    "title": "Rust Programming Language",
                    "url": "https://www.rust-lang.org/",
                    "content": "A language empowering everyone to build reliable and efficient software.",
                    "score": 0.95
                }
            ]
        })))
        .mount(&server)
        .await;

    let mut config = base_config();
    config.search.tavily_api_key = Some("tvly-integration-secret".to_string());
    config.search.tavily_base_url = server.uri();

    let provider = TavilyProvider::from_config(&config.search).expect("provider should build");
    let app = build_router(AppState::with_search_provider(config, Arc::new(provider)));

    let (status, json) = send_search(
        app,
        serde_json::json!({
            "query": "What is Rust programming language?",
            "max_results": 5
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["query"], "What is Rust programming language?");
    assert_eq!(json["results"].as_array().map(Vec::len), Some(1));
    assert_eq!(json["results"][0]["title"], "Rust Programming Language");
    assert_eq!(json["results"][0]["url"], "https://www.rust-lang.org/");
    assert_eq!(json["results"][0]["score"], 0.95);
    assert!(!json.to_string().contains("tvly-integration-secret"));
}

#[tokio::test]
async fn search_web_rejects_empty_query_with_400() {
    let provider = StubSearchProvider {
        result: Ok(SearchResponse {
            query: String::new(),
            results: vec![SearchResult {
                title: "unused".into(),
                url: "https://example.com".into(),
                content: "unused".into(),
                score: 1.0,
            }],
        }),
    };
    let app = build_router(AppState::with_search_provider(
        base_config(),
        Arc::new(provider),
    ));

    let (status, json) = send_search(
        app,
        serde_json::json!({
            "query": "   ",
            "max_results": 5
        }),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "bad_request");
}

#[tokio::test]
async fn search_web_rejects_out_of_range_max_results_with_400() {
    let provider = StubSearchProvider {
        result: Ok(SearchResponse {
            query: String::new(),
            results: vec![],
        }),
    };
    let app = build_router(AppState::with_search_provider(
        base_config(),
        Arc::new(provider),
    ));

    let (status, json) = send_search(
        app,
        serde_json::json!({
            "query": "rust",
            "max_results": 50
        }),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "bad_request");
}

#[tokio::test]
async fn search_web_maps_timeout_to_504() {
    let provider = StubSearchProvider {
        result: Err(|| SearchError::Timeout),
    };
    let app = build_router(AppState::with_search_provider(
        base_config(),
        Arc::new(provider),
    ));

    let (status, json) = send_search(
        app,
        serde_json::json!({
            "query": "rust"
        }),
    )
    .await;

    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(json["error"]["code"], "gateway_timeout");
    assert_eq!(
        json["error"]["message"],
        "search provider request timed out"
    );
}

#[tokio::test]
async fn search_web_maps_missing_api_key_to_503() {
    let app = build_router(AppState::new(base_config()));

    let (status, json) = send_search(
        app,
        serde_json::json!({
            "query": "rust"
        }),
    )
    .await;

    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(json["error"]["code"], "service_unavailable");
}
