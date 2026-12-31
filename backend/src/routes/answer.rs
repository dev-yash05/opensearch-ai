use axum::Json;
use axum::extract::State;
use serde::Deserialize;

use crate::answer::AnswerResponse;
use crate::app::AppState;
use crate::error::AppError;

/// JSON request payload for `POST /api/v1/answer`.
#[derive(Debug, Deserialize)]
pub struct AnswerRequest {
    pub query: String,
}

/// `POST /api/v1/answer` endpoint.
pub async fn generate_answer(
    State(state): State<AppState>,
    Json(payload): Json<AnswerRequest>,
) -> Result<Json<AnswerResponse>, AppError> {
    let response = state.answer_service.generate_answer(&payload.query).await?;
    Ok(Json(response))
}
