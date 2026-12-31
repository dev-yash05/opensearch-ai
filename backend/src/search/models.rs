use serde::{Deserialize, Serialize};

use crate::search::provider::SearchError;

const MAX_QUERY_LEN: usize = 500;

/// Search depth supported by web search providers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchDepth {
    #[default]
    Basic,
    Advanced,
}

impl SearchDepth {
    /// Parses a search depth string (`"basic"` or `"advanced"`).
    pub fn parse(value: &str) -> Result<Self, SearchError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "basic" => Ok(Self::Basic),
            "advanced" => Ok(Self::Advanced),
            other => Err(SearchError::Validation(format!(
                "invalid search_depth '{other}'; expected 'basic' or 'advanced'"
            ))),
        }
    }
}

/// Validated, provider-agnostic web search request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchRequest {
    pub query: String,
    pub max_results: u8,
    pub search_depth: SearchDepth,
    pub include_answer: bool,
    pub include_raw_content: bool,
}

impl SearchRequest {
    /// Validates and constructs a `SearchRequest`.
    pub fn new(
        query: impl Into<String>,
        max_results: u8,
        max_results_limit: u8,
        search_depth: SearchDepth,
    ) -> Result<Self, SearchError> {
        let trimmed = query.into().trim().to_string();
        if trimmed.is_empty() {
            return Err(SearchError::Validation(
                "query must not be empty".to_string(),
            ));
        }
        if trimmed.chars().count() > MAX_QUERY_LEN {
            return Err(SearchError::Validation(format!(
                "query must not exceed {MAX_QUERY_LEN} characters"
            )));
        }
        if max_results == 0 || max_results > max_results_limit {
            return Err(SearchError::Validation(format!(
                "max_results must be between 1 and {max_results_limit}"
            )));
        }

        Ok(Self {
            query: trimmed,
            max_results,
            search_depth,
            include_answer: false,
            include_raw_content: false,
        })
    }
}

/// Normalized search result item returned by any `SearchProvider`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub content: String,
    pub score: f64,
}

/// Normalized search response returned by any `SearchProvider`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResponse {
    pub query: String,
    pub results: Vec<SearchResult>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_and_trims_query() {
        let req = SearchRequest::new("  What is Rust?  ", 5, 20, SearchDepth::Basic)
            .expect("valid request should succeed");
        assert_eq!(req.query, "What is Rust?");
        assert_eq!(req.max_results, 5);
    }

    #[test]
    fn rejects_empty_query() {
        let err = SearchRequest::new("   ", 5, 20, SearchDepth::Basic).unwrap_err();
        assert!(matches!(err, SearchError::Validation(_)));
    }

    #[test]
    fn rejects_overly_long_query() {
        let long_query = "a".repeat(MAX_QUERY_LEN + 1);
        let err = SearchRequest::new(long_query, 5, 20, SearchDepth::Basic).unwrap_err();
        assert!(matches!(err, SearchError::Validation(_)));
    }

    #[test]
    fn rejects_out_of_range_max_results() {
        let zero = SearchRequest::new("rust", 0, 20, SearchDepth::Basic).unwrap_err();
        assert!(matches!(zero, SearchError::Validation(_)));

        let over = SearchRequest::new("rust", 21, 20, SearchDepth::Basic).unwrap_err();
        assert!(matches!(over, SearchError::Validation(_)));
    }
}
