use axum::response::sse::Event;
use serde::Serialize;

use crate::llm::TokenUsage;

/// Source metadata returned alongside a grounded answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SourceMetadata {
    pub id: String,
    pub title: String,
    pub url: String,
    pub cited_in_answer: bool,
}

/// Response payload for `POST /api/v1/answer`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AnswerResponse {
    pub answer: String,
    pub sources: Vec<SourceMetadata>,
    pub model: String,
    pub usage: Option<TokenUsage>,
}

/// Payload for `event: searching`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SearchingEvent {
    pub query: String,
}

/// Payload for `event: sources`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SourcesEvent {
    pub sources: Vec<SourceMetadata>,
}

/// Payload for `event: generating`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GeneratingEvent {
    pub model: String,
}

/// Payload for `event: delta`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeltaEvent {
    pub text: String,
}

/// Payload for `event: citations`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CitationsEvent {
    pub sources: Vec<SourceMetadata>,
}

/// Payload for `event: done`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DoneEvent {
    pub model: String,
    pub usage: Option<TokenUsage>,
    pub total_elapsed_ms: u64,
    pub time_to_first_delta_ms: Option<u64>,
}

/// Payload for `event: error`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StreamErrorEvent {
    pub code: &'static str,
    pub message: String,
}

/// Typed SSE events emitted by `POST /api/v1/answer/stream`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnswerStreamEvent {
    Searching(SearchingEvent),
    Sources(SourcesEvent),
    Generating(GeneratingEvent),
    Delta(DeltaEvent),
    Citations(CitationsEvent),
    Done(DoneEvent),
    Error(StreamErrorEvent),
}

impl AnswerStreamEvent {
    /// Returns the SSE event name.
    pub fn event_name(&self) -> &'static str {
        match self {
            Self::Searching(_) => "searching",
            Self::Sources(_) => "sources",
            Self::Generating(_) => "generating",
            Self::Delta(_) => "delta",
            Self::Citations(_) => "citations",
            Self::Done(_) => "done",
            Self::Error(_) => "error",
        }
    }

    /// Serializes this event into an Axum SSE `Event`.
    pub fn to_axum_event(&self) -> Event {
        let builder = Event::default().event(self.event_name());
        let json = match self {
            Self::Searching(p) => serde_json::to_string(p),
            Self::Sources(p) => serde_json::to_string(p),
            Self::Generating(p) => serde_json::to_string(p),
            Self::Delta(p) => serde_json::to_string(p),
            Self::Citations(p) => serde_json::to_string(p),
            Self::Done(p) => serde_json::to_string(p),
            Self::Error(p) => serde_json::to_string(p),
        };

        match json {
            Ok(data) => builder.data(data),
            Err(_) => Event::default()
                .event("error")
                .data(r#"{"code":"internal_error","message":"failed to serialize stream event"}"#),
        }
    }
}
