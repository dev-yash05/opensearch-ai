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

## Project Structure

```text
src/
├── app.rs            # AppState, router assembly, tracing middleware, 404 fallback
├── config.rs         # Environment configuration loading and validation
├── error.rs          # AppError and JSON IntoResponse mapping
├── lib.rs            # Library crate exports
├── main.rs           # Binary entrypoint and server startup
├── telemetry.rs      # Tracing subscriber setup
├── routes/
│   ├── mod.rs        # Route registration
│   ├── health.rs     # GET /health handler
│   └── search.rs     # POST /api/v1/search/web handler
└── search/
    ├── mod.rs        # Search module exports
    ├── models.rs     # SearchRequest, SearchResponse, SearchResult, SearchDepth
    ├── provider.rs   # SearchProvider trait and SearchError
    └── tavily.rs     # TavilyProvider implementation and wiremock unit tests
tests/
├── health_test.rs    # Health and 404 integration tests
└── search_test.rs    # POST /api/v1/search/web integration tests
```

## Configuration

Copy `.env.example` to `.env` and set your `TAVILY_API_KEY`:

| Variable                     | Default                                             | Description                                    |
| ---------------------------- | --------------------------------------------------- | ---------------------------------------------- |
| `HOST`                       | `0.0.0.0`                                           | IP address to bind                             |
| `PORT`                       | `8080`                                              | TCP port (`1`-`65535`)                         |
| `APP_ENV`                    | `development`                                       | `development` (compact) or `production` (JSON) |
| `RUST_LOG`                   | `info,opensearch_ai_backend=debug,tower_http=debug` | `tracing` filter directive                     |
| `TAVILY_API_KEY`             | _(none)_                                            | Tavily API key (required for `/api/v1/search/web`) |
| `TAVILY_BASE_URL`            | `https://api.tavily.com`                            | Tavily API base URL                            |
| `TAVILY_TIMEOUT_SECS`        | `15`                                                | Upstream request timeout in seconds            |
| `TAVILY_SEARCH_DEPTH`        | `basic`                                             | Default search depth (`basic` or `advanced`)   |
| `SEARCH_DEFAULT_MAX_RESULTS` | `5`                                                 | Default `max_results` when omitted             |
| `SEARCH_MAX_RESULTS_LIMIT`   | `20`                                                | Maximum allowed `max_results`                  |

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

## Testing the Search Endpoint

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8080/api/v1/search/web `
  -ContentType "application/json" `
  -Body '{"query":"What is Rust programming language?","max_results":5}'
```
