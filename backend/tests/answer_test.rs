use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use http_body_util::BodyExt;
use tower::ServiceExt;
use wiremock::matchers::{header as wiremock_header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use opensearch_ai_backend::app::{AppState, build_router};
use opensearch_ai_backend::config::{AppConfig, AppEnv, GeminiConfig, SearchConfig};
use opensearch_ai_backend::llm::{GeminiProvider, LlmError, LlmProvider, LlmRequest, LlmResponse};
use opensearch_ai_backend::search::{
    SearchError, SearchProvider, SearchRequest, SearchResponse, SearchResult, TavilyProvider,
};

struct StubSearch(Vec<SearchResult>);

#[async_trait]
impl SearchProvider for StubSearch {
    async fn search(&self, request: &SearchRequest) -> Result<SearchResponse, SearchError> {
        Ok(SearchResponse {
            query: request.query.clone(),
            results: self.0.clone(),
        })
    }
}

struct StubLlm(Result<String, fn() -> LlmError>);

#[async_trait]
impl LlmProvider for StubLlm {
    async fn generate(&self, _request: &LlmRequest) -> Result<LlmResponse, LlmError> {
        match &self.0 {
            Ok(text) => Ok(LlmResponse {
                text: text.clone(),
                model: "gemini-2.5-flash".to_string(),
                usage: None,
            }),
            Err(err_fn) => Err(err_fn()),
        }
    }

    fn model_name(&self) -> &str {
        "gemini-2.5-flash"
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

async fn send_answer(
    app: axum::Router,
    body: serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    let response = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/answer")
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
async fn answer_endpoint_runs_full_wiremock_pipeline() {
    let tavily_server = MockServer::start().await;
    let gemini_server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/search"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "query": "How does ownership work in Rust?",
            "results": [
                {
                    "title": "Understanding Ownership",
                    "url": "https://doc.rust-lang.org/book/ch04-00-understanding-ownership.html",
                    "content": "Each value in Rust has an owner, and there can only be one owner at a time.",
                    "score": 0.97
                },
                {
                    "title": "References and Borrowing",
                    "url": "https://doc.rust-lang.org/book/ch04-02-references-and-borrowing.html",
                    "content": "References allow you to refer to some value without taking ownership of it.",
                    "score": 0.91
                }
            ]
        })))
        .mount(&tavily_server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1beta/interactions"))
        .and(wiremock_header("x-goog-api-key", "gemini-secret-key"))
        .and(wiremock_header("Api-Revision", "2026-05-20"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "inter-1",
            "status": "completed",
            "model": "gemini-3.5-flash-lite",
            "steps": [
                {
                    "type": "thought",
                    "signature": "sig-secret"
                },
                {
                    "type": "model_output",
                    "content": [
                        {
                            "type": "text",
                            "text": "In Rust, every value has a single owner at any given time [S1]."
                        }
                    ]
                }
            ],
            "usage": {
                "total_input_tokens": 50,
                "total_output_tokens": 14,
                "total_tokens": 64
            }
        })))
        .mount(&gemini_server)
        .await;

    let mut config = base_config();
    config.search.tavily_api_key = Some("tavily-secret-key".to_string());
    config.search.tavily_base_url = tavily_server.uri();
    config.gemini.api_key = Some("gemini-secret-key".to_string());
    config.gemini.base_url = gemini_server.uri();

    let search_provider =
        Arc::new(TavilyProvider::from_config(&config.search).expect("tavily should build"));
    let llm_provider =
        Arc::new(GeminiProvider::from_config(&config.gemini).expect("gemini should build"));

    let app = build_router(AppState::with_providers(
        config,
        search_provider,
        llm_provider,
    ));

    let (status, json) = send_answer(
        app,
        serde_json::json!({ "query": "How does ownership work in Rust?" }),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        json["answer"],
        "In Rust, every value has a single owner at any given time [S1]."
    );
    assert_eq!(json["model"], "gemini-3.5-flash-lite");
    assert_eq!(json["usage"]["input_tokens"], 50);
    assert_eq!(json["usage"]["output_tokens"], 14);
    assert_eq!(json["usage"]["total_tokens"], 64);
    assert_eq!(json["sources"].as_array().map(Vec::len), Some(2));
    assert_eq!(json["sources"][0]["id"], "S1");
    assert_eq!(json["sources"][0]["cited_in_answer"], true);
    assert_eq!(json["sources"][1]["id"], "S2");
    assert_eq!(json["sources"][1]["cited_in_answer"], false);

    let serialized = json.to_string();
    assert!(!serialized.contains("tavily-secret-key"));
    assert!(!serialized.contains("gemini-secret-key"));
}

#[tokio::test]
async fn answer_endpoint_rejects_empty_query_with_400() {
    let app = build_router(AppState::with_providers(
        base_config(),
        Arc::new(StubSearch(vec![])),
        Arc::new(StubLlm(Ok("unused".into()))),
    ));

    let (status, json) = send_answer(app, serde_json::json!({ "query": "   " })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "bad_request");
}

#[tokio::test]
async fn answer_endpoint_returns_422_on_empty_search_results() {
    let app = build_router(AppState::with_providers(
        base_config(),
        Arc::new(StubSearch(vec![])),
        Arc::new(StubLlm(Ok("unused".into()))),
    ));

    let (status, json) = send_answer(app, serde_json::json!({ "query": "obscure topic" })).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unprocessable_entity");
}

#[tokio::test]
async fn answer_endpoint_returns_503_when_gemini_key_missing() {
    let search_provider = Arc::new(StubSearch(vec![SearchResult {
        title: "Rust".into(),
        url: "https://www.rust-lang.org".into(),
        content: "Rust language".into(),
        score: 0.9,
    }]));

    let app = build_router(AppState::with_search_provider(
        base_config(),
        search_provider,
    ));

    let (status, json) = send_answer(app, serde_json::json!({ "query": "What is Rust?" })).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(json["error"]["code"], "service_unavailable");
}

#[tokio::test]
async fn answer_endpoint_maps_gemini_rate_limit_to_429() {
    let search_provider = Arc::new(StubSearch(vec![SearchResult {
        title: "Rust".into(),
        url: "https://www.rust-lang.org".into(),
        content: "Rust language".into(),
        score: 0.9,
    }]));

    let app = build_router(AppState::with_providers(
        base_config(),
        search_provider,
        Arc::new(StubLlm(Err(|| LlmError::RateLimited))),
    ));

    let (status, json) = send_answer(app, serde_json::json!({ "query": "What is Rust?" })).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(json["error"]["code"], "rate_limited");
}

#[tokio::test]
async fn answer_endpoint_maps_gemini_timeout_to_504() {
    let gemini_server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1beta/interactions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_delay(Duration::from_secs(2))
                .set_body_json(serde_json::json!({ "outputs": [] })),
        )
        .mount(&gemini_server)
        .await;

    let mut config = base_config();
    config.gemini.api_key = Some("test-key".to_string());
    config.gemini.base_url = gemini_server.uri();
    config.gemini.timeout_secs = 1;

    let search_provider = Arc::new(StubSearch(vec![SearchResult {
        title: "Rust".into(),
        url: "https://www.rust-lang.org".into(),
        content: "Rust language".into(),
        score: 0.9,
    }]));
    let llm_provider =
        Arc::new(GeminiProvider::from_config(&config.gemini).expect("gemini should build"));

    let app = build_router(AppState::with_providers(
        config,
        search_provider,
        llm_provider,
    ));

    let (status, json) = send_answer(app, serde_json::json!({ "query": "What is Rust?" })).await;
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(json["error"]["code"], "gateway_timeout");
    assert_eq!(json["error"]["message"], "LLM provider request timed out");
}

#[tokio::test]
async fn answer_endpoint_distinguishes_search_timeout_from_llm_timeout() {
    struct TimeoutSearch;

    #[async_trait]
    impl SearchProvider for TimeoutSearch {
        async fn search(&self, _request: &SearchRequest) -> Result<SearchResponse, SearchError> {
            Err(SearchError::Timeout)
        }
    }

    let app = build_router(AppState::with_providers(
        base_config(),
        Arc::new(TimeoutSearch),
        Arc::new(StubLlm(Ok("unused".into()))),
    ));

    let (status, json) = send_answer(app, serde_json::json!({ "query": "What is Rust?" })).await;
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(json["error"]["code"], "gateway_timeout");
    assert_eq!(
        json["error"]["message"],
        "search provider request timed out"
    );
}

#[tokio::test]
async fn answer_service_uses_same_search_request_as_web_search_endpoint() {
    use std::sync::Mutex;

    struct RecordingSearch {
        recorded: Mutex<Vec<SearchRequest>>,
    }

    #[async_trait]
    impl SearchProvider for RecordingSearch {
        async fn search(&self, request: &SearchRequest) -> Result<SearchResponse, SearchError> {
            self.recorded
                .lock()
                .expect("lock should succeed")
                .push(request.clone());
            Ok(SearchResponse {
                query: request.query.clone(),
                results: vec![SearchResult {
                    title: "Rust".into(),
                    url: "https://www.rust-lang.org".into(),
                    content: "Rust ownership".into(),
                    score: 0.95,
                }],
            })
        }
    }

    let recorder = Arc::new(RecordingSearch {
        recorded: Mutex::new(Vec::new()),
    });
    let app = build_router(AppState::with_providers(
        base_config(),
        Arc::clone(&recorder) as Arc<dyn SearchProvider>,
        Arc::new(StubLlm(Ok("Ownership is core to Rust [S1].".into()))),
    ));

    let (search_status, _) = {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/v1/search/web")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::json!({ "query": "Explain ownership in Rust" }).to_string(),
                    ))
                    .expect("request should build"),
            )
            .await
            .expect("request should succeed");
        (resp.status(), ())
    };
    assert_eq!(search_status, StatusCode::OK);

    let (answer_status, _) = send_answer(
        app,
        serde_json::json!({ "query": "Explain ownership in Rust" }),
    )
    .await;
    assert_eq!(answer_status, StatusCode::OK);

    let recorded = recorder.recorded.lock().expect("lock should succeed");
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[0], recorded[1]);
}

#[tokio::test]
async fn answer_endpoint_supports_grouped_citations_and_sets_cited_flags() {
    let search_provider = Arc::new(StubSearch(vec![
        SearchResult {
            title: "Source 1".into(),
            url: "https://example.com/1".into(),
            content: "Content 1".into(),
            score: 0.95,
        },
        SearchResult {
            title: "Source 2".into(),
            url: "https://example.com/2".into(),
            content: "Content 2".into(),
            score: 0.90,
        },
        SearchResult {
            title: "Source 3".into(),
            url: "https://example.com/3".into(),
            content: "Content 3".into(),
            score: 0.85,
        },
    ]));

    let answer_text = "Ownership [S1, S2] and borrowing [S1,S2] work together.";
    let app = build_router(AppState::with_providers(
        base_config(),
        search_provider,
        Arc::new(StubLlm(Ok(answer_text.to_string()))),
    ));

    let (status, json) = send_answer(app, serde_json::json!({ "query": "Rust ownership" })).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["answer"], answer_text);
    assert_eq!(json["sources"][0]["cited_in_answer"], true);
    assert_eq!(json["sources"][1]["cited_in_answer"], true);
    assert_eq!(json["sources"][2]["cited_in_answer"], false);
}

#[tokio::test]
async fn answer_endpoint_rejects_unknown_id_inside_grouped_citation() {
    let search_provider = Arc::new(StubSearch(vec![SearchResult {
        title: "Source 1".into(),
        url: "https://example.com/1".into(),
        content: "Content 1".into(),
        score: 0.95,
    }]));

    let app = build_router(AppState::with_providers(
        base_config(),
        search_provider,
        Arc::new(StubLlm(Ok("Claim [S1, S99].".into()))),
    ));

    let (status, json) = send_answer(app, serde_json::json!({ "query": "Rust ownership" })).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    assert_eq!(json["error"]["code"], "bad_gateway");
}

#[tokio::test]
async fn answer_endpoint_rejects_malformed_citation_group_with_502() {
    let search_provider = Arc::new(StubSearch(vec![SearchResult {
        title: "Source 1".into(),
        url: "https://example.com/1".into(),
        content: "Content 1".into(),
        score: 0.95,
    }]));

    let app = build_router(AppState::with_providers(
        base_config(),
        search_provider,
        Arc::new(StubLlm(Ok("Claim [S1, ].".into()))),
    ));

    let (status, json) = send_answer(app, serde_json::json!({ "query": "Rust ownership" })).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    assert_eq!(json["error"]["code"], "bad_gateway");
}

#[tokio::test]
async fn answer_endpoint_rejects_unknown_citations_with_502() {
    let search_provider = Arc::new(StubSearch(vec![SearchResult {
        title: "Rust".into(),
        url: "https://www.rust-lang.org".into(),
        content: "Rust language".into(),
        score: 0.9,
    }]));

    let app = build_router(AppState::with_providers(
        base_config(),
        search_provider,
        Arc::new(StubLlm(Ok("Rust is safe [S1] and fast [S42].".into()))),
    ));

    let (status, json) = send_answer(app, serde_json::json!({ "query": "What is Rust?" })).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    assert_eq!(json["error"]["code"], "bad_gateway");
}
