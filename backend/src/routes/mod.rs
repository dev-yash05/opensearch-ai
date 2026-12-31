pub mod answer;
pub mod health;
pub mod search;

use axum::Router;
use axum::routing::{get, post};

use crate::app::AppState;

/// Registers all HTTP routes for the application.
pub fn router() -> Router<AppState> {
    Router::new()
        .route("/health", get(health::health_check))
        .route("/api/v1/search/web", post(search::web_search))
        .route("/api/v1/answer", post(answer::generate_answer))
        .route(
            "/api/v1/answer/stream",
            post(answer::generate_answer_stream),
        )
}
