use std::collections::HashSet;

/// Errors returned when validating citation markers in a generated answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CitationError {
    /// One or more cited IDs do not exist in the retrieved sources.
    UnknownIds(Vec<String>),
    /// A bracketed citation group has invalid syntax (e.g. `[S1, ]` or `[S1; S2]`).
    MalformedGroup(String),
}

/// Validates `[S1]` and grouped `[S1, S2, ...]` citation markers in `answer` against `valid_ids`.
///
/// Returns the deduplicated set of cited IDs that exist in `valid_ids`, or `Err(CitationError)`
/// if any citation group is malformed or references an unknown source ID.
pub fn validate_citations(
    answer: &str,
    valid_ids: &[String],
) -> Result<HashSet<String>, CitationError> {
    let valid_set: HashSet<&str> = valid_ids.iter().map(String::as_str).collect();
    let cited_markers = extract_citation_ids(answer)?;

    let mut cited_valid = HashSet::new();
    let mut unknown = Vec::new();

    for id in cited_markers {
        if valid_set.contains(id.as_str()) {
            cited_valid.insert(id);
        } else if !unknown.contains(&id) {
            unknown.push(id);
        }
    }

    if unknown.is_empty() {
        Ok(cited_valid)
    } else {
        Err(CitationError::UnknownIds(unknown))
    }
}

/// Extracts and deduplicates citation IDs from standalone `[S1]` and grouped `[S1, S2]` markers.
pub fn extract_citation_ids(text: &str) -> Result<Vec<String>, CitationError> {
    let mut ids = Vec::new();
    let mut seen = HashSet::new();
    let bytes = text.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'[' {
            // Find matching closing bracket on the same segment without nested '['.
            if let Some(rel_end) = text[i + 1..].find([']', '[']) {
                let end = i + 1 + rel_end;
                if bytes[end] == b']' {
                    // Skip Markdown links such as `[label](https://example.com)` or `[S1](url)`.
                    let is_markdown_link = bytes.get(end + 1) == Some(&b'(');
                    if !is_markdown_link {
                        let inner = &text[i + 1..end];
                        if let Some(group_ids) = parse_citation_group(inner)? {
                            for id in group_ids {
                                if seen.insert(id.clone()) {
                                    ids.push(id);
                                }
                            }
                        }
                    }
                    i = end + 1;
                    continue;
                }
            }
        }
        i += 1;
    }

    Ok(ids)
}

/// Parses the interior of `[...]` if it is a citation group.
///
/// Returns:
/// - `Ok(None)` if the bracketed text is ordinary prose/unrelated content.
/// - `Ok(Some(ids))` if all comma-separated items are valid `S<digits>` IDs.
/// - `Err(CitationError::MalformedGroup)` if it looks like a citation group but is malformed.
fn parse_citation_group(inner: &str) -> Result<Option<Vec<String>>, CitationError> {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }

    let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
    let all_valid = parts.iter().all(|part| is_valid_citation_id(part));
    if all_valid {
        return Ok(Some(parts.into_iter().map(ToString::to_string).collect()));
    }

    let looks_like_citation_attempt =
        parts.iter().any(|part| is_valid_citation_id(part)) || starts_with_s_digit(trimmed);

    if looks_like_citation_attempt {
        return Err(CitationError::MalformedGroup(format!("[{inner}]")));
    }

    Ok(None)
}

fn is_valid_citation_id(token: &str) -> bool {
    let Some(rest) = token.strip_prefix('S') else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
}

fn starts_with_s_digit(token: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.len() >= 2 && bytes[0] == b'S' && bytes[1].is_ascii_digit()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_known_citations_and_tracks_cited_ids() {
        let valid = vec!["S1".to_string(), "S2".to_string(), "S3".to_string()];
        let cited = validate_citations("Rust uses ownership [S1] and borrowing [S3].", &valid)
            .expect("citations should be valid");

        assert!(cited.contains("S1"));
        assert!(!cited.contains("S2"));
        assert!(cited.contains("S3"));
    }

    #[test]
    fn supports_grouped_and_adjacent_citations_with_deduplication() {
        let valid = vec![
            "S1".to_string(),
            "S2".to_string(),
            "S3".to_string(),
            "S4".to_string(),
        ];

        let cited = validate_citations(
            "Ownership [S1, S2, S3], borrowing [S1,S2], repeats [S1, S1, S2], and adjacent [S3][S4].",
            &valid,
        )
        .expect("grouped citations should be valid");

        assert_eq!(cited.len(), 4);
        assert!(cited.contains("S1"));
        assert!(cited.contains("S2"));
        assert!(cited.contains("S3"));
        assert!(cited.contains("S4"));
    }

    #[test]
    fn deduplicates_extracted_ids_in_order() {
        let ids = extract_citation_ids("Text [S1, S1, S2] and [S2, S3] and [S1].")
            .expect("extraction should succeed");
        assert_eq!(ids, vec!["S1", "S2", "S3"]);
    }

    #[test]
    fn rejects_unknown_citation_ids_including_in_groups() {
        let valid = vec!["S1".to_string(), "S2".to_string()];
        let err = validate_citations("Claim [S1, S9] and [S0].", &valid)
            .expect_err("unknown citations must fail validation");

        assert_eq!(
            err,
            CitationError::UnknownIds(vec!["S9".to_string(), "S0".to_string()])
        );
    }

    #[test]
    fn rejects_malformed_citation_groups_explicitly() {
        let valid = vec!["S1".to_string(), "S2".to_string()];

        for malformed in [
            "Claim [S1, ].",
            "Claim [, S1].",
            "Claim [S1, , S2].",
            "Claim [S1, S].",
            "Claim [S1; S2].",
            "Claim [S1 S2].",
        ] {
            let err = validate_citations(malformed, &valid)
                .expect_err("malformed citation group must fail");
            assert!(matches!(err, CitationError::MalformedGroup(_)));
        }
    }

    #[test]
    fn ignores_markdown_links_and_unrelated_bracketed_text() {
        let valid = vec!["S1".to_string()];
        let text = "See [Rust Book](https://doc.rust-lang.org/book/) and [S1](https://example.com) and [Section 1] and [note: important] and [1, 2, 3].";
        let cited = validate_citations(text, &valid).expect("unrelated brackets should be ignored");
        assert!(cited.is_empty());
    }

    #[test]
    fn allows_answers_with_no_citations() {
        let valid = vec!["S1".to_string()];
        let cited = validate_citations("The sources do not provide enough evidence.", &valid)
            .expect("answer without citations should be allowed");
        assert!(cited.is_empty());
    }
}
