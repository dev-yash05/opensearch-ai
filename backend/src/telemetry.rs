use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

use crate::config::AppEnv;

const DEFAULT_LOG_FILTER: &str = "info,opensearch_ai_backend=debug,tower_http=debug";

/// Initializes structured logging via `tracing`.
///
/// Uses JSON output in `AppEnv::Production` and compact human-readable logs
/// in `AppEnv::Development`. Respects `RUST_LOG` when set.
pub fn init_tracing(env: AppEnv) {
    let env_filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(DEFAULT_LOG_FILTER));

    let registry = tracing_subscriber::registry().with(env_filter);

    match env {
        AppEnv::Production => {
            let _ = registry
                .with(tracing_subscriber::fmt::layer().json().flatten_event(true))
                .try_init();
        }
        AppEnv::Development => {
            let _ = registry
                .with(tracing_subscriber::fmt::layer().compact())
                .try_init();
        }
    }
}
