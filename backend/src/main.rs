use std::process::ExitCode;

use tokio::net::TcpListener;

use opensearch_ai_backend::app::{AppState, build_router};
use opensearch_ai_backend::config::AppConfig;
use opensearch_ai_backend::telemetry::init_tracing;

#[tokio::main]
async fn main() -> ExitCode {
    dotenvy::dotenv().ok();

    let config = match AppConfig::from_env() {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("configuration error: {err}");
            return ExitCode::FAILURE;
        }
    };

    init_tracing(config.env);

    let addr = config.socket_addr();
    let listener = match TcpListener::bind(addr).await {
        Ok(listener) => listener,
        Err(err) => {
            tracing::error!(%addr, error = %err, "failed to bind TCP listener");
            return ExitCode::FAILURE;
        }
    };

    tracing::info!(%addr, env = ?config.env, "starting HTTP server");

    let app = build_router(AppState::new(config));

    if let Err(err) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
    {
        tracing::error!(error = %err, "HTTP server terminated with error");
        return ExitCode::FAILURE;
    }

    tracing::info!("HTTP server shut down cleanly");
    ExitCode::SUCCESS
}

async fn shutdown_signal() {
    if let Err(err) = tokio::signal::ctrl_c().await {
        tracing::warn!(error = %err, "failed to listen for shutdown signal");
        return;
    }
    tracing::info!("shutdown signal received");
}
