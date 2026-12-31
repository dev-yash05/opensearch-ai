use std::future::poll_fn;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use futures_core::Stream;
use thiserror::Error;
use tokio::sync::mpsc;

use crate::answer::citations::{CitationError, validate_citations};
use crate::answer::models::{
    AnswerResponse, AnswerStreamEvent, CitationsEvent, DeltaEvent, DoneEvent, GeneratingEvent,
    SearchingEvent, SourceMetadata, SourcesEvent, StreamErrorEvent,
};
use crate::answer::prompt::{build_grounded_request, prepare_sources};
use crate::config::SearchConfig;
use crate::error::AppError;
use crate::llm::{AbortOnDropStream, LlmError, LlmProvider, LlmStreamEvent};
use crate::search::{SearchDepth, SearchError, SearchProvider, SearchRequest};

const ANSWER_STREAM_CAPACITY: usize = 32;

/// Errors produced by the search-to-answer pipeline.
#[derive(Debug, Error)]
pub enum AnswerError {
    #[error("validation error: {0}")]
    Validation(String),

    #[error("search failed: {0}")]
    Search(#[from] SearchError),

    #[error("no search results found for query")]
    NoSearchResults,

    #[error("LLM generation failed: {0}")]
    Llm(#[from] LlmError),

    #[error("generated answer contained unknown citations: {0:?}")]
    InvalidCitations(Vec<String>),

    #[error("generated answer contained malformed citation group: {0}")]
    MalformedCitations(String),
}

/// Orchestrates web search, prompt grounding, LLM generation, and citation validation.
#[derive(Clone)]
pub struct AnswerService {
    search_provider: Arc<dyn SearchProvider>,
    llm_provider: Arc<dyn LlmProvider>,
    default_max_results: u8,
    max_results_limit: u8,
    default_search_depth: SearchDepth,
}

impl AnswerService {
    /// Creates a new `AnswerService` from providers and search configuration.
    pub fn new(
        search_provider: Arc<dyn SearchProvider>,
        llm_provider: Arc<dyn LlmProvider>,
        search_config: &SearchConfig,
    ) -> Self {
        let default_search_depth =
            SearchDepth::parse(&search_config.default_search_depth).unwrap_or_default();

        Self {
            search_provider,
            llm_provider,
            default_max_results: search_config.default_max_results,
            max_results_limit: search_config.max_results_limit,
            default_search_depth,
        }
    }

    /// Validates an incoming answer query and builds a `SearchRequest`.
    pub fn validate_query(&self, raw_query: &str) -> Result<SearchRequest, AnswerError> {
        SearchRequest::new(
            raw_query,
            self.default_max_results,
            self.max_results_limit,
            self.default_search_depth,
        )
        .map_err(|err| match err {
            SearchError::Validation(msg) => AnswerError::Validation(msg),
            other => AnswerError::Search(other),
        })
    }

    /// Executes the full search-to-answer pipeline for `raw_query`.
    pub async fn generate_answer(&self, raw_query: &str) -> Result<AnswerResponse, AnswerError> {
        let request_started = Instant::now();
        let search_request = self.validate_query(raw_query)?;

        let search_provider = self.search_provider.provider_name();
        let llm_provider = self.llm_provider.provider_name();
        let model = self.llm_provider.model_name().to_string();

        tracing::info!(
            provider = search_provider,
            max_results = search_request.max_results,
            search_depth = ?search_request.search_depth,
            "web_search_started"
        );
        let search_started = Instant::now();
        let search_response = match self.search_provider.search(&search_request).await {
            Ok(resp) => resp,
            Err(err) => {
                tracing::warn!(
                    provider = search_provider,
                    elapsed_ms = search_started.elapsed().as_millis() as u64,
                    error = %err,
                    "web_search_failed"
                );
                return Err(AnswerError::Search(err));
            }
        };
        tracing::info!(
            provider = search_provider,
            elapsed_ms = search_started.elapsed().as_millis() as u64,
            result_count = search_response.results.len(),
            "web_search_completed"
        );

        let context_started = Instant::now();
        let prepared_sources = prepare_sources(&search_response.results);
        if prepared_sources.is_empty() {
            return Err(AnswerError::NoSearchResults);
        }
        let llm_request = build_grounded_request(&search_request.query, &prepared_sources);
        tracing::info!(
            provider = search_provider,
            elapsed_ms = context_started.elapsed().as_millis() as u64,
            source_count = prepared_sources.len(),
            "context_building_completed"
        );

        tracing::info!(
            provider = llm_provider,
            model = %model,
            "gemini_generation_started"
        );
        let llm_started = Instant::now();
        let llm_response = match self.llm_provider.generate(&llm_request).await {
            Ok(resp) => resp,
            Err(err) => {
                tracing::warn!(
                    provider = llm_provider,
                    model = %model,
                    elapsed_ms = llm_started.elapsed().as_millis() as u64,
                    error = %err,
                    "gemini_generation_failed"
                );
                return Err(AnswerError::Llm(err));
            }
        };
        tracing::info!(
            provider = llm_provider,
            model = %llm_response.model,
            elapsed_ms = llm_started.elapsed().as_millis() as u64,
            "gemini_generation_completed"
        );

        let citation_started = Instant::now();
        let valid_ids: Vec<String> = prepared_sources.iter().map(|s| s.id.clone()).collect();
        let cited_ids =
            validate_citations(&llm_response.text, &valid_ids).map_err(|err| match err {
                CitationError::UnknownIds(ids) => AnswerError::InvalidCitations(ids),
                CitationError::MalformedGroup(group) => AnswerError::MalformedCitations(group),
            })?;
        tracing::info!(
            elapsed_ms = citation_started.elapsed().as_millis() as u64,
            cited_count = cited_ids.len(),
            total_sources = prepared_sources.len(),
            "citation_validation_completed"
        );

        let sources: Vec<SourceMetadata> = prepared_sources
            .into_iter()
            .map(|src| {
                let cited = cited_ids.contains(&src.id);
                SourceMetadata {
                    id: src.id,
                    title: src.title,
                    url: src.url,
                    cited_in_answer: cited,
                }
            })
            .collect();

        tracing::info!(
            search_provider,
            llm_provider,
            model = %llm_response.model,
            source_count = sources.len(),
            elapsed_ms = request_started.elapsed().as_millis() as u64,
            "request_completed"
        );

        Ok(AnswerResponse {
            answer: llm_response.text,
            sources,
            model: llm_response.model,
            usage: llm_response.usage,
        })
    }

    /// Executes the streaming search-to-answer pipeline for a pre-validated `SearchRequest`.
    pub fn generate_answer_stream(
        &self,
        search_request: SearchRequest,
    ) -> Pin<Box<dyn Stream<Item = AnswerStreamEvent> + Send>> {
        let (tx, rx) = mpsc::channel(ANSWER_STREAM_CAPACITY);
        let search_provider = Arc::clone(&self.search_provider);
        let llm_provider = Arc::clone(&self.llm_provider);

        let handle = tokio::spawn(async move {
            let stream_started = Instant::now();
            let search_provider_name = search_provider.provider_name();
            let llm_provider_name = llm_provider.provider_name();
            let configured_model = llm_provider.model_name().to_string();

            if tx
                .send(AnswerStreamEvent::Searching(SearchingEvent {
                    query: search_request.query.clone(),
                }))
                .await
                .is_err()
            {
                tracing::info!("stream_cancelled_before_search");
                return;
            }

            let search_started = Instant::now();
            let search_response = match search_provider.search(&search_request).await {
                Ok(resp) => resp,
                Err(err) => {
                    let search_duration_ms = search_started.elapsed().as_millis() as u64;
                    tracing::warn!(
                        provider = search_provider_name,
                        search_duration_ms,
                        error = %err,
                        "stream_search_failed"
                    );
                    let _ = tx.send(error_event(AnswerError::Search(err))).await;
                    return;
                }
            };
            let search_duration_ms = search_started.elapsed().as_millis() as u64;
            tracing::info!(
                provider = search_provider_name,
                search_duration_ms,
                result_count = search_response.results.len(),
                "stream_search_completed"
            );

            let prepared_sources = prepare_sources(&search_response.results);
            if prepared_sources.is_empty() {
                tracing::warn!(
                    provider = search_provider_name,
                    search_duration_ms,
                    "stream_no_search_results"
                );
                let _ = tx.send(error_event(AnswerError::NoSearchResults)).await;
                return;
            }

            let initial_sources: Vec<SourceMetadata> = prepared_sources
                .iter()
                .map(|src| SourceMetadata {
                    id: src.id.clone(),
                    title: src.title.clone(),
                    url: src.url.clone(),
                    cited_in_answer: false,
                })
                .collect();

            if tx
                .send(AnswerStreamEvent::Sources(SourcesEvent {
                    sources: initial_sources,
                }))
                .await
                .is_err()
            {
                tracing::info!("stream_cancelled_after_sources");
                return;
            }

            if tx
                .send(AnswerStreamEvent::Generating(GeneratingEvent {
                    model: configured_model.clone(),
                }))
                .await
                .is_err()
            {
                tracing::info!("stream_cancelled_before_generation");
                return;
            }

            let llm_request = build_grounded_request(&search_request.query, &prepared_sources);
            let upstream_started = Instant::now();
            let mut llm_stream = match llm_provider.generate_stream(&llm_request).await {
                Ok(stream) => stream,
                Err(err) => {
                    let upstream_duration_ms = upstream_started.elapsed().as_millis() as u64;
                    tracing::warn!(
                        provider = llm_provider_name,
                        model = %configured_model,
                        upstream_duration_ms,
                        error = %err,
                        "stream_upstream_start_failed"
                    );
                    let _ = tx.send(error_event(AnswerError::Llm(err))).await;
                    return;
                }
            };

            let mut full_answer = String::new();
            let mut time_to_first_delta_ms: Option<u64> = None;
            let mut final_model = configured_model.clone();
            let mut final_usage = None;
            let mut completed = false;

            while let Some(item) = poll_fn(|cx| llm_stream.as_mut().poll_next(cx)).await {
                match item {
                    Ok(LlmStreamEvent::TextDelta(delta)) => {
                        if time_to_first_delta_ms.is_none() {
                            let ttft = upstream_started.elapsed().as_millis() as u64;
                            time_to_first_delta_ms = Some(ttft);
                            tracing::info!(
                                provider = llm_provider_name,
                                model = %configured_model,
                                time_to_first_delta_ms = ttft,
                                "stream_first_delta_received"
                            );
                        }
                        full_answer.push_str(&delta);
                        if tx
                            .send(AnswerStreamEvent::Delta(DeltaEvent { text: delta }))
                            .await
                            .is_err()
                        {
                            tracing::info!(
                                provider = llm_provider_name,
                                stream_duration_ms = stream_started.elapsed().as_millis() as u64,
                                "stream_cancelled_by_client"
                            );
                            return;
                        }
                    }
                    Ok(LlmStreamEvent::Completed { model, usage }) => {
                        completed = true;
                        final_model = model;
                        final_usage = usage;
                    }
                    Err(err) => {
                        let upstream_duration_ms = upstream_started.elapsed().as_millis() as u64;
                        tracing::warn!(
                            provider = llm_provider_name,
                            model = %configured_model,
                            upstream_duration_ms,
                            error = %err,
                            "stream_upstream_failed"
                        );
                        let _ = tx.send(error_event(AnswerError::Llm(err))).await;
                        return;
                    }
                }
            }

            let upstream_duration_ms = upstream_started.elapsed().as_millis() as u64;
            if !completed {
                tracing::warn!(
                    provider = llm_provider_name,
                    model = %configured_model,
                    upstream_duration_ms,
                    "stream_upstream_unexpected_eof"
                );
                let _ = tx
                    .send(error_event(AnswerError::Llm(LlmError::InvalidResponse(
                        "LLM stream ended before completion".to_string(),
                    ))))
                    .await;
                return;
            }

            let valid_ids: Vec<String> = prepared_sources.iter().map(|s| s.id.clone()).collect();
            let cited_ids = match validate_citations(&full_answer, &valid_ids) {
                Ok(ids) => ids,
                Err(CitationError::UnknownIds(ids)) => {
                    tracing::warn!(
                        provider = llm_provider_name,
                        model = %final_model,
                        "stream_citation_validation_failed"
                    );
                    let _ = tx
                        .send(error_event(AnswerError::InvalidCitations(ids)))
                        .await;
                    return;
                }
                Err(CitationError::MalformedGroup(group)) => {
                    tracing::warn!(
                        provider = llm_provider_name,
                        model = %final_model,
                        "stream_malformed_citation_group"
                    );
                    let _ = tx
                        .send(error_event(AnswerError::MalformedCitations(group)))
                        .await;
                    return;
                }
            };

            let updated_sources: Vec<SourceMetadata> = prepared_sources
                .into_iter()
                .map(|src| {
                    let cited = cited_ids.contains(&src.id);
                    SourceMetadata {
                        id: src.id,
                        title: src.title,
                        url: src.url,
                        cited_in_answer: cited,
                    }
                })
                .collect();

            if tx
                .send(AnswerStreamEvent::Citations(CitationsEvent {
                    sources: updated_sources,
                }))
                .await
                .is_err()
            {
                tracing::info!("stream_cancelled_before_citations");
                return;
            }

            let total_elapsed_ms = stream_started.elapsed().as_millis() as u64;
            tracing::info!(
                search_provider = search_provider_name,
                llm_provider = llm_provider_name,
                model = %final_model,
                search_duration_ms,
                upstream_duration_ms,
                time_to_first_delta_ms = ?time_to_first_delta_ms,
                stream_duration_ms = total_elapsed_ms,
                input_tokens = ?final_usage.as_ref().and_then(|u| u.input_tokens),
                output_tokens = ?final_usage.as_ref().and_then(|u| u.output_tokens),
                total_tokens = ?final_usage.as_ref().and_then(|u| u.total_tokens),
                "stream_completed"
            );

            let _ = tx
                .send(AnswerStreamEvent::Done(DoneEvent {
                    model: final_model,
                    usage: final_usage,
                    total_elapsed_ms,
                    time_to_first_delta_ms,
                }))
                .await;
        });

        Box::pin(AbortOnDropStream::new(rx, Some(handle.abort_handle())))
    }
}

fn error_event(err: AnswerError) -> AnswerStreamEvent {
    let app_err = AppError::from(err);
    let (_, code, message) = app_err.into_status_code_and_message();
    AnswerStreamEvent::Error(StreamErrorEvent { code, message })
}

#[cfg(test)]
mod tests {
    use async_trait::async_trait;

    use super::*;
    use crate::llm::{LlmEventStream, LlmRequest, LlmResponse, LlmStreamEvent};
    use crate::search::{SearchResponse, SearchResult};

    struct StubSearch(Vec<SearchResult>);

    #[async_trait]
    impl SearchProvider for StubSearch {
        async fn search(&self, request: &SearchRequest) -> Result<SearchResponse, SearchError> {
            Ok(SearchResponse {
                query: request.query.clone(),
                results: self.0.clone(),
            })
        }
    }

    struct StubLlm(String);

    #[async_trait]
    impl LlmProvider for StubLlm {
        async fn generate(&self, _request: &LlmRequest) -> Result<LlmResponse, LlmError> {
            Ok(LlmResponse {
                text: self.0.clone(),
                model: "gemini-2.5-flash".to_string(),
                usage: None,
            })
        }

        async fn generate_stream(&self, _request: &LlmRequest) -> Result<LlmEventStream, LlmError> {
            let (tx, rx) = mpsc::channel(4);
            let _ = tx.send(Ok(LlmStreamEvent::TextDelta(self.0.clone()))).await;
            let _ = tx
                .send(Ok(LlmStreamEvent::Completed {
                    model: "gemini-2.5-flash".to_string(),
                    usage: None,
                }))
                .await;
            Ok(Box::pin(AbortOnDropStream::new(rx, None)))
        }

        fn model_name(&self) -> &str {
            "gemini-2.5-flash"
        }
    }

    #[tokio::test]
    async fn returns_no_search_results_when_search_is_empty() {
        let svc = AnswerService::new(
            Arc::new(StubSearch(vec![])),
            Arc::new(StubLlm("unused".into())),
            &SearchConfig::default(),
        );

        let err = svc.generate_answer("obscure query").await.unwrap_err();
        assert!(matches!(err, AnswerError::NoSearchResults));
    }

    #[tokio::test]
    async fn rejects_answer_with_unknown_citations() {
        let svc = AnswerService::new(
            Arc::new(StubSearch(vec![SearchResult {
                title: "Rust".into(),
                url: "https://www.rust-lang.org".into(),
                content: "Rust is fast.".into(),
                score: 0.9,
            }])),
            Arc::new(StubLlm("Rust is fast [S1] and safe [S99].".into())),
            &SearchConfig::default(),
        );

        let err = svc.generate_answer("What is Rust?").await.unwrap_err();
        assert!(matches!(err, AnswerError::InvalidCitations(ids) if ids == vec!["S99"]));
    }

    #[tokio::test]
    async fn generates_grounded_answer_with_citation_metadata() {
        let svc = AnswerService::new(
            Arc::new(StubSearch(vec![
                SearchResult {
                    title: "Rust Ownership".into(),
                    url: "https://doc.rust-lang.org/book/ch04-00-understanding-ownership.html"
                        .into(),
                    content: "Ownership is Rust's most unique feature.".into(),
                    score: 0.95,
                },
                SearchResult {
                    title: "Rust Borrowing".into(),
                    url: "https://doc.rust-lang.org/book/ch04-02-references-and-borrowing.html"
                        .into(),
                    content: "References allow borrowing without taking ownership.".into(),
                    score: 0.9,
                },
            ])),
            Arc::new(StubLlm(
                "Rust manages memory through ownership rules [S1].".into(),
            )),
            &SearchConfig::default(),
        );

        let resp = svc
            .generate_answer("How does ownership work in Rust?")
            .await
            .expect("answer should succeed");

        assert_eq!(
            resp.answer,
            "Rust manages memory through ownership rules [S1]."
        );
        assert_eq!(resp.model, "gemini-2.5-flash");
        assert_eq!(resp.sources.len(), 2);
        assert!(resp.sources[0].cited_in_answer);
        assert!(!resp.sources[1].cited_in_answer);
    }
}
