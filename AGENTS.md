# OpenSearch AI — Project Instructions

## Project Overview
Build a production-quality AI-powered web search engine
inspired by Perplexity AI.

The application searches the web, extracts relevant content,
uses LLMs to generate grounded answers, and displays citations.

## Architecture

### Frontend
- Next.js
- TypeScript
- Tailwind CSS
- shadcn/ui
- App Router

### Backend
- Rust
- Axum
- Tokio
- SQLx
- Serde
- Reqwest
- Tracing

### Infrastructure
- PostgreSQL
- Redis
- Docker Compose

### AI and Search
- Multiple LLM providers through a common interface
- Tavily for web search initially
- Server-Sent Events for answer streaming

## Engineering Rules

1. Use modular monolith architecture.
2. Follow clean separation of concerns.
3. Never put business logic inside HTTP handlers.
4. Use async Rust wherever appropriate.
5. Handle errors explicitly.
6. Never hardcode API keys or secrets.
7. Use environment variables for configuration.
8. Use PostgreSQL migrations.
9. Write unit and integration tests.
10. Document important architectural decisions.
11. Avoid unnecessary abstractions.
12. Do not generate the entire application in one go.

## Development Workflow

- Work phase by phase.
- Explain architectural decisions.
- Inspect existing code before modifying it.
- Never overwrite working code without permission.
- Run formatting, linting and tests after changes.
- Keep README.md updated.
- Use conventional commits.

## Current Objective

Phase 1:
Set up the Rust backend foundation using Axum,
Tokio, configuration management, structured logging,
health-check endpoint and error handling.
