use std::sync::Arc;

use axum::Router;
use tower_http::trace::TraceLayer;

use crate::answer::AnswerService;
use crate::config::AppConfig;
use crate::error::AppError;
use crate::llm::{GeminiProvider, LlmProvider};
use crate::routes;
use crate::search::{SearchProvider, TavilyProvider};

/// Shared application state passed to route handlers.
#[derive(Clone)]
pub struct AppState {
    pub config: AppConfig,
    pub search_provider: Arc<dyn SearchProvider>,
    pub answer_service: Arc<AnswerService>,
}

impl AppState {
    /// Creates a new `AppState` from loaded configuration.
    pub fn new(config: AppConfig) -> Self {
        let search_provider: Arc<dyn SearchProvider> = Arc::new(
            TavilyProvider::from_config(&config.search)
                .expect("Tavily HTTP client should initialize"),
        );
        let llm_provider: Arc<dyn LlmProvider> = Arc::new(
            GeminiProvider::from_config(&config.gemini)
                .expect("Gemini HTTP client should initialize"),
        );
        let answer_service = Arc::new(AnswerService::new(
            Arc::clone(&search_provider),
            llm_provider,
            &config.search,
        ));
        Self {
            config,
            search_provider,
            answer_service,
        }
    }

    /// Creates an `AppState` with a custom `SearchProvider` (useful for search tests).
    pub fn with_search_provider(
        config: AppConfig,
        search_provider: Arc<dyn SearchProvider>,
    ) -> Self {
        let llm_provider: Arc<dyn LlmProvider> = Arc::new(
            GeminiProvider::from_config(&config.gemini)
                .expect("Gemini HTTP client should initialize"),
        );
        let answer_service = Arc::new(AnswerService::new(
            Arc::clone(&search_provider),
            llm_provider,
            &config.search,
        ));
        Self {
            config,
            search_provider,
            answer_service,
        }
    }

    /// Creates an `AppState` with custom search and LLM providers (useful for answer tests).
    pub fn with_providers(
        config: AppConfig,
        search_provider: Arc<dyn SearchProvider>,
        llm_provider: Arc<dyn LlmProvider>,
    ) -> Self {
        let answer_service = Arc::new(AnswerService::new(
            Arc::clone(&search_provider),
            llm_provider,
            &config.search,
        ));
        Self {
            config,
            search_provider,
            answer_service,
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
