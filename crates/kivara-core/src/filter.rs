//! Type-safe, composable metadata filters evaluated against chunk JSON
//! metadata.
//!
//! Filters are a small AST — [`MetadataFilter`] — evaluated in Rust (no SQL
//! string building, so no injection surface) and applied uniformly across
//! lexical, vector and hybrid retrieval lanes. A missing key never matches;
//! `Not` inverts that result, mirroring SQL `NULL` semantics: unknown values
//! are not equal to anything.
//!
//! ```rust
//! use kivara_core::filter::{MetadataFilter, Scalar};
//! let filter = MetadataFilter::and(
//!     MetadataFilter::eq("kind", Scalar::String("code".into())),
//!     MetadataFilter::gt("char_len", Scalar::Number(40.0)),
//! );
//! assert!(filter.matches(&serde_json::json!({ "kind": "code", "char_len": 64 })));
//! assert!(!filter.matches(&serde_json::json!({ "kind": "text" })));
//! ```

use serde::{Deserialize, Serialize};

/// A scalar literal a metadata value can be compared against.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", untagged)]
pub enum Scalar {
    /// JSON string.
    String(String),
    /// JSON number (all numeric metadata is compared as `f64`).
    Number(f64),
    /// JSON boolean.
    Bool(bool),
}

impl Scalar {
    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(value) => Some(*value),
            _ => None,
        }
    }
}

/// Composable metadata predicate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", content = "value", rename_all = "snake_case")]
pub enum MetadataFilter {
    /// Field equals `value`.
    Eq { key: String, value: Scalar },
    /// Field does not equal `value`.
    Ne { key: String, value: Scalar },
    /// Numeric field greater than `value`.
    Gt { key: String, value: Scalar },
    /// Numeric field greater than or equal to `value`.
    Gte { key: String, value: Scalar },
    /// Numeric field less than `value`.
    Lt { key: String, value: Scalar },
    /// Numeric field less than or equal to `value`.
    Lte { key: String, value: Scalar },
    /// Field equals any of `values`.
    In { key: String, values: Vec<Scalar> },
    /// String field contains `substring` (case-sensitive).
    Contains { key: String, substring: String },
    /// Logical AND of two filters.
    And {
        left: Box<MetadataFilter>,
        right: Box<MetadataFilter>,
    },
    /// Logical OR of two filters.
    Or {
        left: Box<MetadataFilter>,
        right: Box<MetadataFilter>,
    },
    /// Logical negation of one filter.
    Not { filter: Box<MetadataFilter> },
}

impl MetadataFilter {
    /// Convenience constructor for [`Self::Eq`].
    #[must_use]
    pub fn eq(key: impl Into<String>, value: Scalar) -> Self {
        Self::Eq {
            key: key.into(),
            value,
        }
    }

    /// Convenience constructor for [`Self::Gt`].
    #[must_use]
    pub fn gt(key: impl Into<String>, value: Scalar) -> Self {
        Self::Gt {
            key: key.into(),
            value,
        }
    }

    /// Convenience constructor for [`Self::And`].
    #[must_use]
    pub fn and(left: MetadataFilter, right: MetadataFilter) -> Self {
        Self::And {
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    /// Convenience constructor for [`Self::Or`].
    #[must_use]
    pub fn or(left: MetadataFilter, right: MetadataFilter) -> Self {
        Self::Or {
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    /// Convenience constructor for [`Self::Not`].
    #[must_use]
    pub fn negated(filter: MetadataFilter) -> Self {
        Self::Not {
            filter: Box::new(filter),
        }
    }

    /// Evaluates the predicate against one chunk's metadata JSON object.
    #[must_use]
    pub fn matches(&self, metadata: &serde_json::Value) -> bool {
        match self {
            Self::Eq { key, value } => {
                field(metadata, key).is_some_and(|field| scalar_eq(field, value))
            }
            Self::Ne { key, value } => {
                field(metadata, key).is_some_and(|field| !scalar_eq(field, value))
            }
            Self::Gt { key, value } => {
                field(metadata, key).is_some_and(|field| compare(field, value, |a, b| a > b))
            }
            Self::Gte { key, value } => {
                field(metadata, key).is_some_and(|field| compare(field, value, |a, b| a >= b))
            }
            Self::Lt { key, value } => {
                field(metadata, key).is_some_and(|field| compare(field, value, |a, b| a < b))
            }
            Self::Lte { key, value } => {
                field(metadata, key).is_some_and(|field| compare(field, value, |a, b| a <= b))
            }
            Self::In { key, values } => field(metadata, key)
                .is_some_and(|field| values.iter().any(|value| scalar_eq(field, value))),
            Self::Contains { key, substring } => field(metadata, key).is_some_and(|field| {
                field
                    .as_str()
                    .is_some_and(|text| text.contains(substring.as_str()))
            }),
            Self::And { left, right } => left.matches(metadata) && right.matches(metadata),
            Self::Or { left, right } => left.matches(metadata) || right.matches(metadata),
            Self::Not { filter } => !filter.matches(metadata),
        }
    }
}

fn field<'a>(metadata: &'a serde_json::Value, key: &str) -> Option<&'a serde_json::Value> {
    metadata.as_object()?.get(key)
}

fn scalar_eq(field: &serde_json::Value, scalar: &Scalar) -> bool {
    match scalar {
        Scalar::String(wanted) => field.as_str() == Some(wanted.as_str()),
        Scalar::Number(wanted) => field.as_f64() == Some(*wanted),
        Scalar::Bool(wanted) => field.as_bool() == Some(*wanted),
    }
}

/// Numeric or lexicographic comparison. Non-comparable types never match.
fn compare(
    field: &serde_json::Value,
    scalar: &Scalar,
    predicate: impl Fn(f64, f64) -> bool,
) -> bool {
    match (field, scalar) {
        (serde_json::Value::String(text), Scalar::String(wanted)) => {
            let ordering = text.as_str().cmp(wanted);
            predicate(ordering_to_f64(ordering), 0.0)
        }
        _ => match (field.as_f64(), scalar.as_f64()) {
            (Some(field), Some(wanted)) => predicate(field, wanted),
            _ => false,
        },
    }
}

fn ordering_to_f64(ordering: std::cmp::Ordering) -> f64 {
    match ordering {
        std::cmp::Ordering::Less => -1.0,
        std::cmp::Ordering::Equal => 0.0,
        std::cmp::Ordering::Greater => 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn equality_and_inequality() {
        let filter = MetadataFilter::eq("kind", Scalar::String("code".into()));
        assert!(filter.matches(&json!({ "kind": "code" })));
        assert!(!filter.matches(&json!({ "kind": "text" })));
        assert!(!filter.matches(&json!({})));

        let not_eq = MetadataFilter::Ne {
            key: "kind".into(),
            value: Scalar::String("text".into()),
        };
        assert!(not_eq.matches(&json!({ "kind": "code" })));
        assert!(
            !not_eq.matches(&json!({})),
            "missing keys never match, even Ne"
        );
    }

    #[test]
    fn numeric_comparisons() {
        let gt = MetadataFilter::gt("char_len", Scalar::Number(40.0));
        assert!(gt.matches(&json!({ "char_len": 64 })));
        assert!(!gt.matches(&json!({ "char_len": 40 })));
        assert!(
            !gt.matches(&json!({ "char_len": "64" })),
            "string is not numeric"
        );
        assert!(!gt.matches(&json!({})));

        let lte = MetadataFilter::Lte {
            key: "char_len".into(),
            value: Scalar::Number(64.0),
        };
        assert!(lte.matches(&json!({ "char_len": 64 })));
        assert!(!lte.matches(&json!({ "char_len": 65 })));

        let gte = MetadataFilter::Gte {
            key: "char_len".into(),
            value: Scalar::Number(64.0),
        };
        assert!(gte.matches(&json!({ "char_len": 64 })));
        let lt = MetadataFilter::Lt {
            key: "char_len".into(),
            value: Scalar::Number(64.0),
        };
        assert!(lt.matches(&json!({ "char_len": 63.5 })));
        assert!(!lt.matches(&json!({ "char_len": 64 })));
    }

    #[test]
    fn membership_and_substrings() {
        let filter = MetadataFilter::In {
            key: "language".into(),
            values: vec![
                Scalar::String("rust".into()),
                Scalar::String("python".into()),
            ],
        };
        assert!(filter.matches(&json!({ "language": "python" })));
        assert!(!filter.matches(&json!({ "language": "go" })));

        let contains = MetadataFilter::Contains {
            key: "language".into(),
            substring: "script".into(),
        };
        assert!(contains.matches(&json!({ "language": "typescript" })));
        assert!(!contains.matches(&json!({ "language": "rust" })));
    }

    #[test]
    fn boolean_fields() {
        let filter = MetadataFilter::eq("fenced", Scalar::Bool(true));
        assert!(filter.matches(&json!({ "fenced": true })));
        assert!(!filter.matches(&json!({ "fenced": false })));
        assert!(!filter.matches(&json!({ "fenced": "true" })));
    }

    #[test]
    fn compound_and_or_not() {
        let compound = MetadataFilter::and(
            MetadataFilter::eq("kind", Scalar::String("code".into())),
            MetadataFilter::or(
                MetadataFilter::gt("char_len", Scalar::Number(40.0)),
                MetadataFilter::Contains {
                    key: "language".into(),
                    substring: "py".into(),
                },
            ),
        );
        assert!(compound.matches(&json!({ "kind": "code", "char_len": 64, "language": "rust" })));
        assert!(compound.matches(&json!({ "kind": "code", "char_len": 1, "language": "python" })));
        assert!(!compound.matches(&json!({ "kind": "text", "char_len": 64 })));

        let negated = MetadataFilter::negated(compound);
        assert!(!negated.matches(&json!({ "kind": "code", "char_len": 64, "language": "rust" })));
        assert!(negated.matches(&json!({ "kind": "text" })));
    }

    #[test]
    fn missing_keys_and_non_objects_never_match() {
        let filter = MetadataFilter::eq("kind", Scalar::String("code".into()));
        assert!(!filter.matches(&json!(null)));
        assert!(!filter.matches(&json!("code")));
        assert!(!filter.matches(&json!({ "other": "code" })));
    }

    #[test]
    fn filters_serialize_roundtrip() {
        let filter = MetadataFilter::and(
            MetadataFilter::eq("kind", Scalar::String("code".into())),
            MetadataFilter::gt("char_len", Scalar::Number(10.0)),
        );
        let json = serde_json::to_string(&filter).expect("serialize");
        let parsed: MetadataFilter = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(filter, parsed);
    }
}
