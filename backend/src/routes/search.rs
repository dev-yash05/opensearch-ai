use axum::Json;
use axum::extract::State;
use serde::Deserialize;

use crate::app::AppState;
use crate::error::AppError;
use crate::search::{SearchDepth, SearchRequest, SearchResponse};

/// JSON request payload for `POST /api/v1/search/web`.
#[derive(Debug, Deserialize)]
pub struct WebSearchRequest {
    pub query: String,
    pub max_results: Option<u8>,
    pub search_depth: Option<SearchDepth>,
}

/// `POST /api/v1/search/web` endpoint.
pub async fn web_search(
    State(state): State<AppState>,
    Json(payload): Json<WebSearchRequest>,
) -> Result<Json<SearchResponse>, AppError> {
    let max_results = payload
        .max_results
        .unwrap_or(state.config.search.default_max_results);

    let search_depth = match payload.search_depth {
        Some(depth) => depth,
        None => SearchDepth::parse(&state.config.search.default_search_depth)?,
    };

    let search_request = SearchRequest::new(
        payload.query,
        max_results,
        state.config.search.max_results_limit,
        search_depth,
    )?;

    let response = state.search_provider.search(&search_request).await?;
    Ok(Json(response))
}
