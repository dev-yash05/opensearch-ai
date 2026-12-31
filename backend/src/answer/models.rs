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
