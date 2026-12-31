# OpenSearch AI — Backend

Rust backend service for OpenSearch AI, built as a modular monolith using Axum and Tokio.

## Implemented Scope

### Phase 1 — Core Foundation
- **HTTP Server & Runtime**: Axum + Tokio with graceful shutdown (`Ctrl+C`)
- **Configuration**: Environment-based `AppConfig` (`HOST`, `PORT`, `APP_ENV`, `RUST_LOG`) with `.env` support via `dotenvy`
- **Structured Logging**: `tracing` + `tracing-subscriber` (compact logs in `development`, JSON logs in `production`) + `tower-http` request tracing
- **Error Handling**: Unified `AppError` enum mapping to structured JSON error envelopes (`{ "error": { "code", "message" } }`)
- **Health Check**: `GET /health` liveness endpoint

### Phase 3 — Web Search Infrastructure
- **Provider Abstraction**: Async `SearchProvider` trait returning normalized `SearchResponse` and `SearchResult` models
- **Tavily Integration**: `TavilyProvider` built on `reqwest` with configurable timeout, search depth, and result limits
- **Secret Safety**: `TAVILY_API_KEY` is loaded from the environment, redacted in `Debug` output, and never returned in API responses or logs
- **Validation & Error Mapping**: Query and `max_results` validation (`400`), missing API key (`503`), upstream failures (`502`), and timeouts (`504`)
- **Search Endpoint**: `POST /api/v1/search/web`

### Phase 4 — AI-Powered Answer Generation
- **LLM Abstraction**: Async `LlmProvider` trait with `GeminiProvider` using Google's stateless, non-streaming Interactions REST API (`POST /v1beta/interactions`)
- **Grounded Answer Pipeline**: Validates query, retrieves and deduplicates web sources (`S1..Sn`), bounds context size, generates a grounded answer, and validates all `[S*]` citations
- **Prompt Security**: Separates `system_instruction` from `<retrieved_sources>` untrusted data, instructs the model to ignore embedded webpage directives, and strips any internal thought/reasoning blocks
- **Answer Endpoint**: `POST /api/v1/answer`

### Phase 5 — Real-Time AI Answer Streaming
- **Streaming LLM Abstraction**: Extended `LlmProvider` with `generate_stream` returning a provider-independent `LlmEventStream` backed by Gemini's upstream SSE stream (`stream: true`, `Api-Revision: 2026-05-20`)
- **Robust Upstream SSE Parsing**: Incremental byte-buffered parser handling fragmented chunks, split multi-byte UTF-8, multiple events per chunk, thought-step filtering, and unexpected EOF
- **Streaming Endpoint**: `POST /api/v1/answer/stream` emitting `searching`, `sources`, `generating`, `delta`, `citations`, `done`, and `error` SSE events with keep-alive and client-disconnect cancellation

## Project Structure

```text
src/
├── app.rs            # AppState, router assembly, tracing middleware, 404 fallback
├── config.rs         # Environment configuration loading and validation
├── error.rs          # AppError and JSON IntoResponse mapping
├── lib.rs            # Library crate exports
├── main.rs           # Binary entrypoint and server startup
├── telemetry.rs      # Tracing subscriber setup
├── answer/
│   ├── mod.rs        # Answer module exports
│   ├── citations.rs  # Citation marker extraction and validation
│   ├── models.rs     # AnswerResponse and SourceMetadata
│   ├── prompt.rs     # Source deduplication, truncation, and grounded prompt builder
│   └── service.rs    # AnswerService orchestration pipeline
├── llm/
│   ├── mod.rs        # LLM module exports
│   ├── gemini.rs     # GeminiProvider (Interactions REST API) and wiremock tests
│   ├── models.rs     # LlmRequest, LlmResponse, LlmStreamEvent, TokenUsage
│   ├── provider.rs   # LlmProvider trait and LlmError
│   └── sse.rs        # Incremental byte-level SSE parser and Gemini stream decoder
├── routes/
│   ├── mod.rs        # Route registration
│   ├── answer.rs     # POST /api/v1/answer handler
│   ├── health.rs     # GET /health handler
│   └── search.rs     # POST /api/v1/search/web handler
└── search/
    ├── mod.rs        # Search module exports
    ├── models.rs     # SearchRequest, SearchResponse, SearchResult, SearchDepth
    ├── provider.rs   # SearchProvider trait and SearchError
    └── tavily.rs     # TavilyProvider implementation and wiremock unit tests
tests/
├── answer_test.rs    # POST /api/v1/answer integration tests
├── health_test.rs    # Health and 404 integration tests
└── search_test.rs    # POST /api/v1/search/web integration tests
```

## Configuration

Copy `.env.example` to `.env` and set your `TAVILY_API_KEY` and `GEMINI_API_KEY`:

| Variable                     | Default                                             | Description                                      |
| ---------------------------- | --------------------------------------------------- | ------------------------------------------------ |
| `HOST`                       | `0.0.0.0`                                           | IP address to bind                               |
| `PORT`                       | `8080`                                              | TCP port (`1`-`65535`)                           |
| `APP_ENV`                    | `development`                                       | `development` (compact) or `production` (JSON)   |
| `RUST_LOG`                   | `info,opensearch_ai_backend=debug,tower_http=debug` | `tracing` filter directive                       |
| `TAVILY_API_KEY`             | _(none)_                                            | Tavily API key (required for web search)         |
| `TAVILY_BASE_URL`            | `https://api.tavily.com`                            | Tavily API base URL                              |
| `TAVILY_TIMEOUT_SECS`        | `15`                                                | Tavily request timeout in seconds                |
| `TAVILY_SEARCH_DEPTH`        | `basic`                                             | Default search depth (`basic` or `advanced`)     |
| `SEARCH_DEFAULT_MAX_RESULTS` | `5`                                                 | Default `max_results` when omitted               |
| `SEARCH_MAX_RESULTS_LIMIT`   | `20`                                                | Maximum allowed `max_results`                    |
| `GEMINI_API_KEY`             | _(none)_                                            | Google Gemini API key (required for `/answer`)   |
| `GEMINI_MODEL`               | `gemini-2.5-flash`                                  | Gemini model ID                                  |
| `GEMINI_BASE_URL`            | `https://generativelanguage.googleapis.com`         | Gemini API base URL                              |
| `GEMINI_TIMEOUT_SECS`        | `30`                                                | Gemini request timeout in seconds                |

## Development Commands

```powershell
# Format code
cargo fmt

# Run formatting check
cargo fmt --check

# Run linter
cargo clippy --all-targets -- -D warnings

# Run unit and integration tests
cargo test

# Start the server
cargo run
```

## Testing the Endpoints

```powershell
# Web Search
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8080/api/v1/search/web `
  -ContentType "application/json" `
  -Body '{"query":"What is Rust programming language?","max_results":5}'

# Grounded Answer
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8080/api/v1/answer `
  -ContentType "application/json" `
  -Body '{"query":"How does ownership work in Rust?"}'

# Streaming Grounded Answer (SSE)
curl.exe -N -X POST http://127.0.0.1:8080/api/v1/answer/stream `
  -H "Content-Type: application/json" `
  -d '{"query":"Explain Rust ownership"}'
```
