use std::net::{IpAddr, Ipv4Addr};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use tower::ServiceExt;

use opensearch_ai_backend::app::{AppState, build_router};
use opensearch_ai_backend::config::{AppConfig, AppEnv, GeminiConfig, SearchConfig};

fn test_app() -> axum::Router {
    let config = AppConfig {
        host: IpAddr::V4(Ipv4Addr::LOCALHOST),
        port: 8080,
        env: AppEnv::Development,
        search: SearchConfig::default(),
        gemini: GeminiConfig::default(),
    };
    build_router(AppState::new(config))
}

#[tokio::test]
async fn health_check_returns_ok_json() {
    let app = test_app();

    let response = app
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .expect("request should build"),
        )
        .await
        .expect("request should succeed");

    assert_eq!(response.status(), StatusCode::OK);

    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body should collect")
        .to_bytes();
    let body: serde_json::Value =
        serde_json::from_slice(&bytes).expect("response should be valid JSON");

    assert_eq!(body["status"], "ok");
    assert_eq!(body["service"], "opensearch-ai-backend");
    assert_eq!(body["version"], env!("CARGO_PKG_VERSION"));
}

#[tokio::test]
async fn unknown_route_returns_structured_404() {
    let app = test_app();

    let response = app
        .oneshot(
            Request::builder()
                .uri("/does-not-exist")
                .body(Body::empty())
                .expect("request should build"),
        )
        .await
        .expect("request should succeed");

    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body should collect")
        .to_bytes();
    let body: serde_json::Value =
        serde_json::from_slice(&bytes).expect("response should be valid JSON");

    assert_eq!(body["error"]["code"], "not_found");
    assert_eq!(
        body["error"]["message"],
        "the requested resource was not found"
    );
}
