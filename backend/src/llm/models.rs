use std::pin::Pin;
use std::task::{Context, Poll};

use futures_core::Stream;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio::task::AbortHandle;

use crate::llm::provider::LlmError;

/// Provider-agnostic request sent to an `LlmProvider`.
#[derive(Debug, Clone, PartialEq)]
pub struct LlmRequest {
    pub system_instruction: String,
    pub prompt: String,
    pub max_output_tokens: u32,
    pub temperature: f32,
}

/// Optional token usage metadata returned by an LLM provider.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
    pub total_tokens: Option<u32>,
}

/// Normalized response returned by an `LlmProvider`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmResponse {
    pub text: String,
    pub model: String,
    pub usage: Option<TokenUsage>,
}

/// Provider-independent streaming event emitted by `LlmProvider::generate_stream`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlmStreamEvent {
    TextDelta(String),
    Completed {
        model: String,
        usage: Option<TokenUsage>,
    },
}

/// Boxed, `Send` stream of `LlmStreamEvent` items.
pub type LlmEventStream = Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send>>;

/// Bounded `mpsc::Receiver` stream that aborts its producer task when dropped.
pub struct AbortOnDropStream<T> {
    rx: mpsc::Receiver<T>,
    abort_handle: Option<AbortHandle>,
}

impl<T> AbortOnDropStream<T> {
    /// Wraps a bounded receiver and optional producer `AbortHandle`.
    pub fn new(rx: mpsc::Receiver<T>, abort_handle: Option<AbortHandle>) -> Self {
        Self { rx, abort_handle }
    }
}

impl<T> Stream for AbortOnDropStream<T> {
    type Item = T;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

impl<T> Drop for AbortOnDropStream<T> {
    fn drop(&mut self) {
        if let Some(handle) = self.abort_handle.take() {
            handle.abort();
        }
    }
}
