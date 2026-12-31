use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};

use axum::Json;
use axum::extract::State;
use axum::response::Sse;
use axum::response::sse::{Event, KeepAlive};
use futures_core::Stream;
use serde::Deserialize;

use crate::answer::{AnswerResponse, AnswerStreamEvent};
use crate::app::AppState;
use crate::error::AppError;

/// JSON request payload for `POST /api/v1/answer` and `POST /api/v1/answer/stream`.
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

/// `POST /api/v1/answer/stream` SSE endpoint.
pub async fn generate_answer_stream(
    State(state): State<AppState>,
    Json(payload): Json<AnswerRequest>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>> + Send>, AppError> {
    let search_request = state.answer_service.validate_query(&payload.query)?;
    let inner = state.answer_service.generate_answer_stream(search_request);
    Ok(Sse::new(AxumSseStream(inner)).keep_alive(KeepAlive::default()))
}

struct AxumSseStream(Pin<Box<dyn Stream<Item = AnswerStreamEvent> + Send>>);

impl Stream for AxumSseStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.0.as_mut().poll_next(cx) {
            Poll::Ready(Some(event)) => Poll::Ready(Some(Ok(event.to_axum_event()))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}
