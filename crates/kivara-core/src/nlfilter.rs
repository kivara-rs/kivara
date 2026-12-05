//! Natural-language metadata filter builder.
//!
//! Translates plain-English rules such as `"finance docs from 2026"` into a
//! typed [`MetadataFilter`] AST, so the Studio UI can offer a friendly filter
//! box without ever building SQL or evaluating untrusted expressions. The
//! vocabulary is deliberately small, deterministic and offline — no LLM call.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::filter::{MetadataFilter, Scalar};

/// Errors raised while translating a natural-language filter.
#[derive(Debug, Error)]
pub enum NlFilterError {
    /// The input was empty or whitespace.
    #[error("natural-language filter is empty")]
    Empty,
    /// No supported rule could be recognized.
    #[error("no supported filter rule found in: {0}")]
    Unsupported(String),
    /// A year token was not a plausible 4-digit year.
    #[error("invalid year in filter: {0}")]
    InvalidYear(String),
}

/// Result of translating a natural-language filter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NaturalFilter {
    /// The typed predicate, ready for `SearchFilter.metadata`.
    pub filter: MetadataFilter,
    /// Human-readable explanations of the recognized rules.
    pub rules: Vec<String>,
    /// Original input, kept for UI display.
    pub input: String,
}

/// Translates plain English into a composable metadata filter.
///
/// Recognized rules (combined with AND; `" or "` joins AND-groups with OR):
/// - `"<word> docs|documents|files"` → `category == <word>`
/// - `"from|since|in|after|before|until <year>"` → `year >= / == / > / < <year>`
/// - `"<word> from|since|in|after|before|until <year>"` → `category == <word>`
///   AND the corresponding year rule
/// - `"language|lang <code>"` → `language == <code>`
/// - `"tagged|tag <word>"` → `tags contains <word>`
/// - `"kind|type <word>"` → `kind == <word>`
/// - `"collection <word>"` → `collection == <word>`
/// - `"public"` / `"private"` → `visibility == public|private`
///
/// # Errors
/// Fails on empty input, an invalid year token, or when no rule is recognized.
pub fn parse_natural_filter(input: &str) -> Result<NaturalFilter, NlFilterError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(NlFilterError::Empty);
    }
    let groups = split_or(trimmed);
    let mut parsed: Vec<MetadataFilter> = Vec::new();
    let mut rules: Vec<String> = Vec::new();
    for group in &groups {
        let (filter, mut group_rules) = parse_and_group(group)?;
        parsed.push(filter);
        rules.append(&mut group_rules);
    }
    let filter = fold_or(parsed);
    Ok(NaturalFilter {
        filter,
        rules,
        input: trimmed.to_string(),
    })
}

/// Splits on a case-insensitive, whitespace-delimited `or`.
fn split_or(input: &str) -> Vec<String> {
    let words: Vec<&str> = input.split_whitespace().collect();
    let mut groups: Vec<String> = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    for word in words {
        if word.eq_ignore_ascii_case("or") && !current.is_empty() {
            groups.push(current.join(" "));
            current.clear();
        } else {
            current.push(word);
        }
    }
    if !current.is_empty() {
        groups.push(current.join(" "));
    }
    groups
}

fn fold_or(mut filters: Vec<MetadataFilter>) -> MetadataFilter {
    let Some(mut acc) = filters.pop() else {
        return MetadataFilter::eq("never_matches", Scalar::Bool(false));
    };
    while let Some(next) = filters.pop() {
        acc = MetadataFilter::or(next, acc);
    }
    acc
}

fn fold_and(mut filters: Vec<MetadataFilter>) -> MetadataFilter {
    let Some(mut acc) = filters.pop() else {
        return MetadataFilter::eq("never_matches", Scalar::Bool(false));
    };
    while let Some(next) = filters.pop() {
        acc = MetadataFilter::and(next, acc);
    }
    acc
}

fn words_of(group: &str) -> Vec<String> {
    group
        .split(|ch: char| !ch.is_alphanumeric() && ch != '-' && ch != '_')
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

fn parse_year(token: &str) -> Result<f64, NlFilterError> {
    let year: i64 = token
        .parse()
        .map_err(|_| NlFilterError::InvalidYear(token.to_string()))?;
    if !(1000..=9999).contains(&year) {
        return Err(NlFilterError::InvalidYear(token.to_string()));
    }
    Ok(year as f64)
}

fn year_rule(keyword: &str, year: f64) -> (MetadataFilter, String) {
    let value = Scalar::Number(year);
    match keyword {
        "from" | "since" => (
            MetadataFilter::Gte {
                key: "year".into(),
                value,
            },
            format!("year >= {}", year as i64),
        ),
        "after" => (
            MetadataFilter::Gt {
                key: "year".into(),
                value,
            },
            format!("year > {}", year as i64),
        ),
        "before" | "until" => (
            MetadataFilter::Lt {
                key: "year".into(),
                value,
            },
            format!("year < {}", year as i64),
        ),
        _ => (
            MetadataFilter::eq("year", value),
            format!("year == {}", year as i64),
        ),
    }
}

fn parse_and_group(group: &str) -> Result<(MetadataFilter, Vec<String>), NlFilterError> {
    let words = words_of(group);
    let mut filters: Vec<MetadataFilter> = Vec::new();
    let mut rules: Vec<String> = Vec::new();
    let mut index = 0usize;
    while index < words.len() {
        let word = words[index].as_str();
        let next = words.get(index + 1).map(String::as_str);

        if matches!(word, "from" | "since" | "in" | "after" | "before" | "until") {
            if let Some(token) = next
                && token.len() == 4
                && token.bytes().all(|byte| byte.is_ascii_digit())
            {
                let year = parse_year(token)?;
                let (filter, rule) = year_rule(word, year);
                filters.push(filter);
                rules.push(rule);
                index += 2;
                continue;
            }
            if word == "in" {
                index += 1;
                continue;
            }
            return Err(NlFilterError::InvalidYear(next.unwrap_or("").to_string()));
        }

        if matches!(word, "language" | "lang")
            && let Some(value) = next
        {
            filters.push(MetadataFilter::eq("language", Scalar::String(value.into())));
            rules.push(format!("language == {value}"));
            index += 2;
            continue;
        }

        if matches!(word, "tagged" | "tag")
            && let Some(value) = next
        {
            filters.push(MetadataFilter::Contains {
                key: "tags".into(),
                substring: value.into(),
            });
            rules.push(format!("tags contains {value}"));
            index += 2;
            continue;
        }

        if matches!(word, "kind" | "type")
            && let Some(value) = next
        {
            filters.push(MetadataFilter::eq("kind", Scalar::String(value.into())));
            rules.push(format!("kind == {value}"));
            index += 2;
            continue;
        }

        if word == "collection"
            && let Some(value) = next
        {
            filters.push(MetadataFilter::eq(
                "collection",
                Scalar::String(value.into()),
            ));
            rules.push(format!("collection == {value}"));
            index += 2;
            continue;
        }

        if matches!(word, "public" | "private") {
            filters.push(MetadataFilter::eq(
                "visibility",
                Scalar::String(word.into()),
            ));
            rules.push(format!("visibility == {word}"));
            index += 1;
            continue;
        }

        if next.is_some_and(|value| matches!(value, "docs" | "documents" | "files")) {
            filters.push(MetadataFilter::eq("category", Scalar::String(word.into())));
            rules.push(format!("category == {word}"));
            index += 2;
            continue;
        }

        // `<word> <year-preposition> <year>` names a category scoped in time,
        // e.g. "reports in 2026" → category == reports AND year == 2026.
        if let Some(keyword) = next
            && matches!(
                keyword,
                "from" | "since" | "in" | "after" | "before" | "until"
            )
            && let Some(year_token) = words.get(index + 2)
            && year_token.len() == 4
            && year_token.bytes().all(|byte| byte.is_ascii_digit())
        {
            let year = parse_year(year_token)?;
            filters.push(MetadataFilter::eq("category", Scalar::String(word.into())));
            rules.push(format!("category == {word}"));
            let (filter, rule) = year_rule(keyword, year);
            filters.push(filter);
            rules.push(rule);
            index += 3;
            continue;
        }

        // Conjunctions and unrecognized filler words are skipped, but the
        // group must still produce at least one rule.
        index += 1;
    }

    if filters.is_empty() {
        return Err(NlFilterError::Unsupported(group.to_string()));
    }
    Ok((fold_and(filters), rules))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::Scalar;
    use serde_json::json;

    #[test]
    fn finance_docs_from_2026_becomes_two_and_rules() {
        let parsed = match parse_natural_filter("finance docs from 2026") {
            Ok(parsed) => parsed,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(parsed.rules, vec!["category == finance", "year >= 2026"]);
        let metadata = json!({ "category": "finance", "year": 2026 });
        assert!(parsed.filter.matches(&metadata));
        assert!(
            !parsed
                .filter
                .matches(&json!({ "category": "finance", "year": 2025 }))
        );
        assert!(
            !parsed
                .filter
                .matches(&json!({ "category": "legal", "year": 2026 }))
        );
    }

    #[test]
    fn or_groups_are_combined() {
        let parsed = match parse_natural_filter("finance docs or legal docs") {
            Ok(parsed) => parsed,
            Err(error) => panic!("{error}"),
        };
        assert!(parsed.filter.matches(&json!({ "category": "finance" })));
        assert!(parsed.filter.matches(&json!({ "category": "legal" })));
        assert!(!parsed.filter.matches(&json!({ "category": "hr" })));
    }

    #[test]
    fn language_tag_tagged_and_visibility_rules() {
        let parsed = match parse_natural_filter("language zh tagged budget private") {
            Ok(parsed) => parsed,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(parsed.rules.len(), 3);
        assert!(parsed.filter.matches(&json!({
            "language": "zh", "tags": "q4-budget-report", "visibility": "private"
        })));
        assert!(!parsed.filter.matches(&json!({
            "language": "zh", "tags": "budget", "visibility": "public"
        })));
    }

    #[test]
    fn year_comparisons_and_kind_rules() {
        let parsed = match parse_natural_filter("kind code after 2020 before 2025") {
            Ok(parsed) => parsed,
            Err(error) => panic!("{error}"),
        };
        assert!(
            parsed
                .filter
                .matches(&json!({ "kind": "code", "year": 2023 }))
        );
        assert!(
            !parsed
                .filter
                .matches(&json!({ "kind": "code", "year": 2025 }))
        );
        assert_eq!(parsed.rules.len(), 3);
    }

    #[test]
    fn unsupported_or_empty_input_is_rejected() {
        assert!(parse_natural_filter("").is_err());
        assert!(parse_natural_filter("   ").is_err());
        assert!(parse_natural_filter("please find something nice").is_err());
        assert!(parse_natural_filter("from abc").is_err());
    }

    #[test]
    fn filter_serializes_roundtrip() {
        let parsed = match parse_natural_filter("finance docs from 2026") {
            Ok(parsed) => parsed,
            Err(error) => panic!("{error}"),
        };
        let value = match serde_json::to_value(&parsed.filter) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let decoded: MetadataFilter = match serde_json::from_value(value) {
            Ok(filter) => filter,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(decoded, parsed.filter);
    }

    #[test]
    fn scalar_number_is_used_for_years() {
        let parsed = match parse_natural_filter("reports in 2026") {
            Ok(parsed) => parsed,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(parsed.rules, vec!["category == reports", "year == 2026"]);
        assert!(
            parsed
                .filter
                .matches(&json!({ "category": "reports", "year": 2026 }))
        );
        let _ = Scalar::Number(2026.0);
    }
}
