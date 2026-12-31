use std::sync::Arc;

use axum::Router;
use tower_http::trace::TraceLayer;

use crate::config::AppConfig;
use crate::error::AppError;
use crate::routes;
use crate::search::{SearchProvider, TavilyProvider};

/// Shared application state passed to route handlers.
#[derive(Clone)]
pub struct AppState {
    pub config: AppConfig,
    pub search_provider: Arc<dyn SearchProvider>,
}

impl AppState {
    /// Creates a new `AppState` from loaded configuration.
    pub fn new(config: AppConfig) -> Self {
        let provider = TavilyProvider::from_config(&config.search)
            .expect("Tavily HTTP client should initialize");
        Self {
            config,
            search_provider: Arc::new(provider),
        }
    }

    /// Creates an `AppState` with a custom `SearchProvider` (useful for tests).
    pub fn with_search_provider(
        config: AppConfig,
        search_provider: Arc<dyn SearchProvider>,
    ) -> Self {
        Self {
            config,
            search_provider,
        }
    }
}

/// Builds the Axum router with routes, middleware, and structured 404 fallback.
pub fn build_router(state: AppState) -> Router {
    routes::router()
        .fallback(not_found_fallback)
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn not_found_fallback() -> AppError {
    AppError::NotFound("the requested resource was not found".to_string())
}
