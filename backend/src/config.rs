use std::fmt;
use std::net::{IpAddr, SocketAddr};

use thiserror::Error;

/// Runtime environment for the backend service.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppEnv {
    Development,
    Production,
}

impl AppEnv {
    /// Parses an environment name into `AppEnv`.
    pub fn parse(value: &str) -> Result<Self, ConfigError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "development" | "dev" => Ok(Self::Development),
            "production" | "prod" => Ok(Self::Production),
            other => Err(ConfigError::InvalidValue {
                key: "APP_ENV",
                message: format!(
                    "unsupported environment '{other}'; expected 'development' or 'production'"
                ),
            }),
        }
    }
}

/// Search provider configuration loaded from environment variables.
#[derive(Clone, PartialEq, Eq)]
pub struct SearchConfig {
    pub tavily_api_key: Option<String>,
    pub tavily_base_url: String,
    pub tavily_timeout_secs: u64,
    pub default_max_results: u8,
    pub max_results_limit: u8,
    pub default_search_depth: String,
}

impl fmt::Debug for SearchConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SearchConfig")
            .field(
                "tavily_api_key",
                &self.tavily_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("tavily_base_url", &self.tavily_base_url)
            .field("tavily_timeout_secs", &self.tavily_timeout_secs)
            .field("default_max_results", &self.default_max_results)
            .field("max_results_limit", &self.max_results_limit)
            .field("default_search_depth", &self.default_search_depth)
            .finish()
    }
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            tavily_api_key: None,
            tavily_base_url: "https://api.tavily.com".to_string(),
            tavily_timeout_secs: 15,
            default_max_results: 5,
            max_results_limit: 20,
            default_search_depth: "basic".to_string(),
        }
    }
}

/// Gemini LLM provider configuration loaded from environment variables.
#[derive(Clone, PartialEq, Eq)]
pub struct GeminiConfig {
    pub api_key: Option<String>,
    pub model: String,
    pub base_url: String,
    pub timeout_secs: u64,
}

impl fmt::Debug for GeminiConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiConfig")
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .field("timeout_secs", &self.timeout_secs)
            .finish()
    }
}

impl Default for GeminiConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            model: "gemini-2.5-flash".to_string(),
            base_url: "https://generativelanguage.googleapis.com".to_string(),
            timeout_secs: 30,
        }
    }
}

/// Application configuration loaded from environment variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppConfig {
    pub host: IpAddr,
    pub port: u16,
    pub env: AppEnv,
    pub search: SearchConfig,
    pub gemini: GeminiConfig,
}

/// Errors returned when loading or validating application configuration.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ConfigError {
    #[error("invalid value for {key}: {message}")]
    InvalidValue { key: &'static str, message: String },
}

impl AppConfig {
    /// Loads configuration from process environment variables.
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Loads configuration using a custom lookup function (useful for deterministic tests).
    pub fn from_lookup<F>(lookup: F) -> Result<Self, ConfigError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let host_raw = lookup("HOST").unwrap_or_else(|| "0.0.0.0".to_string());
        let host: IpAddr = host_raw.parse().map_err(|err| ConfigError::InvalidValue {
            key: "HOST",
            message: format!("invalid IP address '{host_raw}': {err}"),
        })?;

        let port_raw = lookup("PORT").unwrap_or_else(|| "8080".to_string());
        let port: u16 = port_raw.parse().map_err(|err| ConfigError::InvalidValue {
            key: "PORT",
            message: format!("invalid port '{port_raw}': {err}"),
        })?;
        if port == 0 {
            return Err(ConfigError::InvalidValue {
                key: "PORT",
                message: "port must be between 1 and 65535".to_string(),
            });
        }

        let env_raw = lookup("APP_ENV").unwrap_or_else(|| "development".to_string());
        let env = AppEnv::parse(&env_raw)?;

        let tavily_api_key = lookup("TAVILY_API_KEY")
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());

        let tavily_base_url = lookup("TAVILY_BASE_URL")
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "https://api.tavily.com".to_string());

        let tavily_timeout_secs: u64 = lookup("TAVILY_TIMEOUT_SECS")
            .unwrap_or_else(|| "15".to_string())
            .parse()
            .map_err(|err| ConfigError::InvalidValue {
                key: "TAVILY_TIMEOUT_SECS",
                message: format!("invalid timeout seconds: {err}"),
            })?;
        if tavily_timeout_secs == 0 {
            return Err(ConfigError::InvalidValue {
                key: "TAVILY_TIMEOUT_SECS",
                message: "timeout must be greater than 0".to_string(),
            });
        }

        let max_results_limit: u8 = lookup("SEARCH_MAX_RESULTS_LIMIT")
            .unwrap_or_else(|| "20".to_string())
            .parse()
            .map_err(|err| ConfigError::InvalidValue {
                key: "SEARCH_MAX_RESULTS_LIMIT",
                message: format!("invalid max results limit: {err}"),
            })?;
        if max_results_limit == 0 {
            return Err(ConfigError::InvalidValue {
                key: "SEARCH_MAX_RESULTS_LIMIT",
                message: "max results limit must be between 1 and 255".to_string(),
            });
        }

        let default_max_results: u8 = lookup("SEARCH_DEFAULT_MAX_RESULTS")
            .unwrap_or_else(|| "5".to_string())
            .parse()
            .map_err(|err| ConfigError::InvalidValue {
                key: "SEARCH_DEFAULT_MAX_RESULTS",
                message: format!("invalid default max results: {err}"),
            })?;
        if default_max_results == 0 || default_max_results > max_results_limit {
            return Err(ConfigError::InvalidValue {
                key: "SEARCH_DEFAULT_MAX_RESULTS",
                message: format!("default max results must be between 1 and {max_results_limit}"),
            });
        }

        let default_search_depth = lookup("TAVILY_SEARCH_DEPTH")
            .unwrap_or_else(|| "basic".to_string())
            .trim()
            .to_ascii_lowercase();
        if default_search_depth != "basic" && default_search_depth != "advanced" {
            return Err(ConfigError::InvalidValue {
                key: "TAVILY_SEARCH_DEPTH",
                message: "expected 'basic' or 'advanced'".to_string(),
            });
        }

        let gemini_api_key = lookup("GEMINI_API_KEY")
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());

        let gemini_model = lookup("GEMINI_MODEL")
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "gemini-2.5-flash".to_string());

        let gemini_base_url = lookup("GEMINI_BASE_URL")
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "https://generativelanguage.googleapis.com".to_string());

        let gemini_timeout_secs: u64 = lookup("GEMINI_TIMEOUT_SECS")
            .unwrap_or_else(|| "30".to_string())
            .parse()
            .map_err(|err| ConfigError::InvalidValue {
                key: "GEMINI_TIMEOUT_SECS",
                message: format!("invalid timeout seconds: {err}"),
            })?;
        if gemini_timeout_secs == 0 {
            return Err(ConfigError::InvalidValue {
                key: "GEMINI_TIMEOUT_SECS",
                message: "timeout must be greater than 0".to_string(),
            });
        }

        Ok(Self {
            host,
            port,
            env,
            search: SearchConfig {
                tavily_api_key,
                tavily_base_url,
                tavily_timeout_secs,
                default_max_results,
                max_results_limit,
                default_search_depth,
            },
            gemini: GeminiConfig {
                api_key: gemini_api_key,
                model: gemini_model,
                base_url: gemini_base_url,
                timeout_secs: gemini_timeout_secs,
            },
        })
    }

    /// Returns the socket address the HTTP server should bind to.
    pub fn socket_addr(&self) -> SocketAddr {
        SocketAddr::new(self.host, self.port)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::net::{IpAddr, Ipv4Addr};

    use super::*;

    fn lookup_from<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        let map: HashMap<&str, &str> = pairs.iter().copied().collect();
        move |key| map.get(key).map(|v| (*v).to_string())
    }

    #[test]
    fn loads_defaults_when_env_is_empty() {
        let cfg = AppConfig::from_lookup(lookup_from(&[])).expect("defaults should load");
        assert_eq!(cfg.host, IpAddr::V4(Ipv4Addr::UNSPECIFIED));
        assert_eq!(cfg.port, 8080);
        assert_eq!(cfg.env, AppEnv::Development);
    }

    #[test]
    fn loads_custom_values() {
        let cfg = AppConfig::from_lookup(lookup_from(&[
            ("HOST", "127.0.0.1"),
            ("PORT", "3000"),
            ("APP_ENV", "production"),
        ]))
        .expect("custom config should load");

        assert_eq!(cfg.host, IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert_eq!(cfg.port, 3000);
        assert_eq!(cfg.env, AppEnv::Production);
        assert_eq!(cfg.socket_addr().to_string(), "127.0.0.1:3000");
    }

    #[test]
    fn rejects_invalid_port() {
        let err = AppConfig::from_lookup(lookup_from(&[("PORT", "0")])).unwrap_err();
        assert!(matches!(err, ConfigError::InvalidValue { key: "PORT", .. }));
    }

    #[test]
    fn rejects_invalid_host() {
        let err = AppConfig::from_lookup(lookup_from(&[("HOST", "not-an-ip")])).unwrap_err();
        assert!(matches!(err, ConfigError::InvalidValue { key: "HOST", .. }));
    }

    #[test]
    fn rejects_invalid_app_env() {
        let err = AppConfig::from_lookup(lookup_from(&[("APP_ENV", "staging")])).unwrap_err();
        assert!(matches!(
            err,
            ConfigError::InvalidValue { key: "APP_ENV", .. }
        ));
    }

    #[test]
    fn redacts_tavily_api_key_in_debug_output() {
        let cfg = AppConfig::from_lookup(lookup_from(&[("TAVILY_API_KEY", "tvly-secret-12345")]))
            .expect("config should load");
        let debug_str = format!("{cfg:?}");
        assert!(!debug_str.contains("tvly-secret-12345"));
        assert!(debug_str.contains("[REDACTED]"));
    }

    #[test]
    fn rejects_invalid_search_timeout() {
        let err = AppConfig::from_lookup(lookup_from(&[("TAVILY_TIMEOUT_SECS", "0")])).unwrap_err();
        assert!(matches!(
            err,
            ConfigError::InvalidValue {
                key: "TAVILY_TIMEOUT_SECS",
                ..
            }
        ));
    }

    #[test]
    fn rejects_invalid_search_depth() {
        let err =
            AppConfig::from_lookup(lookup_from(&[("TAVILY_SEARCH_DEPTH", "deep")])).unwrap_err();
        assert!(matches!(
            err,
            ConfigError::InvalidValue {
                key: "TAVILY_SEARCH_DEPTH",
                ..
            }
        ));
    }

    #[test]
    fn redacts_gemini_api_key_in_debug_output() {
        let cfg = AppConfig::from_lookup(lookup_from(&[("GEMINI_API_KEY", "AIza-secret-key")]))
            .expect("config should load");
        let debug_str = format!("{cfg:?}");
        assert!(!debug_str.contains("AIza-secret-key"));
        assert!(debug_str.contains("[REDACTED]"));
    }

    #[test]
    fn rejects_invalid_gemini_timeout() {
        let err = AppConfig::from_lookup(lookup_from(&[("GEMINI_TIMEOUT_SECS", "0")])).unwrap_err();
        assert!(matches!(
            err,
            ConfigError::InvalidValue {
                key: "GEMINI_TIMEOUT_SECS",
                ..
            }
        ));
    }
}
