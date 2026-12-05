//! Self-evaluating bundles: local retrieval quality measurement.
//!
//! Evaluation cases live inside the `.kiv` bundle (`eval_cases` table). This
//! module contains the pure, deterministic metric math; the CLI gathers
//! per-case retrieval results and feeds them to [`evaluate`]. No telemetry
//! leaves the machine.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors raised while computing an evaluation report.
#[derive(Debug, Error)]
pub enum EvalError {
    /// No cases were supplied.
    #[error("evaluation requires at least one case")]
    NoCases,
    /// `k` must be positive.
    #[error("hit@k requires k > 0")]
    InvalidK,
    /// A supplied result has an empty expected id.
    #[error("evaluation case has an empty expected id")]
    EmptyExpectedId,
}

/// One stored `(query, expected_doc_or_chunk_id, language)` test case.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalCase {
    /// Row id (`0` for a not-yet-persisted case).
    pub id: i64,
    /// Query text.
    pub query: String,
    /// Expected document path or `chunk:<id>` identifier.
    pub expected_id: String,
    /// BCP-47-ish language tag used for per-language breakdowns.
    pub language: String,
    /// Optional human note.
    pub note: String,
}

/// Observed retrieval result for one evaluation case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseResult {
    /// Query that was run.
    pub query: String,
    /// Expected document path or chunk identifier.
    pub expected_id: String,
    /// Language tag of the case.
    pub language: String,
    /// Retrieved document paths / chunk ids, best first.
    pub retrieved: Vec<String>,
    /// End-to-end retrieval latency in milliseconds.
    pub latency_ms: f64,
}

impl CaseResult {
    /// 1-based rank of the expected id in `retrieved`, or `None` on a miss.
    #[must_use]
    pub fn rank(&self) -> Option<usize> {
        self.retrieved
            .iter()
            .position(|hit| hit == &self.expected_id)
            .map(|index| index + 1)
    }

    /// Reciprocal rank (0.0 on a miss).
    #[must_use]
    pub fn reciprocal_rank(&self) -> f64 {
        self.rank().map_or(0.0, |rank| 1.0 / rank as f64)
    }

    /// Whether the expected id appears within the top `k` hits.
    #[must_use]
    pub fn hit_at(&self, k: usize) -> bool {
        self.rank().is_some_and(|rank| rank <= k.max(1))
    }

    /// Builds a result from a case and its observed hits.
    #[must_use]
    pub fn from_case(case: &EvalCase, retrieved: Vec<String>, latency_ms: f64) -> Self {
        Self {
            query: case.query.clone(),
            expected_id: case.expected_id.clone(),
            language: case.language.clone(),
            retrieved,
            latency_ms,
        }
    }
}

/// Per-language quality slice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LanguageMetrics {
    /// Cases in this language.
    pub cases: usize,
    /// Hit@K for this language.
    pub hit_at_k: f64,
    /// Mean reciprocal rank for this language.
    pub mrr: f64,
}

/// A detected regression relative to a baseline report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Regression {
    /// Metric that regressed: `hit_at_k`, `mrr` or `latency_ms`.
    pub metric: String,
    /// Baseline value.
    pub baseline: f64,
    /// Current value.
    pub current: f64,
    /// Human-readable explanation.
    pub detail: String,
}

/// Aggregate evaluation report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    /// Number of evaluated cases.
    pub cases: usize,
    /// Cutoff used for Hit@K.
    pub k: usize,
    /// Fraction of cases whose expected id was found in the top `k` hits.
    pub hit_at_k: f64,
    /// Mean reciprocal rank over all cases.
    pub mrr: f64,
    /// Mean end-to-end latency in milliseconds.
    pub avg_latency_ms: f64,
    /// 95th-percentile latency in milliseconds.
    pub p95_latency_ms: f64,
    /// Total evaluation wall time in milliseconds.
    pub total_latency_ms: f64,
    /// Quality broken down by case language.
    pub per_language: BTreeMap<String, LanguageMetrics>,
    /// Regressions relative to an optional baseline.
    pub regressions: Vec<Regression>,
}

/// Computes Hit@K, MRR and latency statistics from observed case results.
///
/// `baseline` is optional; when supplied, a drop in Hit@K/MRR above `1e-9`
/// or a latency increase above 20% is reported as a regression.
///
/// # Errors
/// Fails on an empty case list, `k == 0`, or an empty expected id.
pub fn evaluate(
    cases: &[CaseResult],
    k: usize,
    baseline: Option<&EvalReport>,
) -> Result<EvalReport, EvalError> {
    if cases.is_empty() {
        return Err(EvalError::NoCases);
    }
    if k == 0 {
        return Err(EvalError::InvalidK);
    }
    if cases.iter().any(|case| case.expected_id.trim().is_empty()) {
        return Err(EvalError::EmptyExpectedId);
    }
    let count = cases.len();
    let hits = cases.iter().filter(|case| case.hit_at(k)).count();
    let hit_at_k = hits as f64 / count as f64;
    let mrr = cases.iter().map(CaseResult::reciprocal_rank).sum::<f64>() / count as f64;
    let total_latency_ms = cases.iter().map(|case| case.latency_ms).sum::<f64>();
    let avg_latency_ms = total_latency_ms / count as f64;

    let mut latencies: Vec<f64> = cases.iter().map(|case| case.latency_ms).collect();
    latencies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p95_index = ((count as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(count - 1);
    let p95_latency_ms = latencies[p95_index];

    let mut grouped: BTreeMap<String, Vec<&CaseResult>> = BTreeMap::new();
    for case in cases {
        let language = if case.language.trim().is_empty() {
            "und".to_string()
        } else {
            case.language.clone()
        };
        grouped.entry(language).or_default().push(case);
    }
    let per_language = grouped
        .into_iter()
        .map(|(language, group)| {
            let size = group.len();
            let group_hits = group.iter().filter(|case| case.hit_at(k)).count();
            let group_mrr =
                group.iter().map(|case| case.reciprocal_rank()).sum::<f64>() / size as f64;
            (
                language,
                LanguageMetrics {
                    cases: size,
                    hit_at_k: group_hits as f64 / size as f64,
                    mrr: group_mrr,
                },
            )
        })
        .collect();

    let mut regressions = Vec::new();
    if let Some(baseline) = baseline {
        if baseline.hit_at_k - hit_at_k > 1e-9 {
            regressions.push(Regression {
                metric: "hit_at_k".into(),
                baseline: baseline.hit_at_k,
                current: hit_at_k,
                detail: "retrieval hit rate regressed".into(),
            });
        }
        if baseline.mrr - mrr > 1e-9 {
            regressions.push(Regression {
                metric: "mrr".into(),
                baseline: baseline.mrr,
                current: mrr,
                detail: "reciprocal rank regressed".into(),
            });
        }
        if baseline.avg_latency_ms > 0.0 && avg_latency_ms > baseline.avg_latency_ms * 1.20 {
            regressions.push(Regression {
                metric: "latency_ms".into(),
                baseline: baseline.avg_latency_ms,
                current: avg_latency_ms,
                detail: "mean latency grew by more than 20%".into(),
            });
        }
    }

    Ok(EvalReport {
        cases: count,
        k,
        hit_at_k,
        mrr,
        avg_latency_ms,
        p95_latency_ms,
        total_latency_ms,
        per_language,
        regressions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn case(expected: &str, retrieved: &[&str], latency: f64) -> CaseResult {
        CaseResult {
            query: "q".into(),
            expected_id: expected.into(),
            language: "en".into(),
            retrieved: retrieved.iter().map(|value| (*value).to_string()).collect(),
            latency_ms: latency,
        }
    }

    #[test]
    fn perfect_retrieval_scores_one() {
        let cases = vec![case("a", &["a", "b"], 1.0), case("b", &["b", "a"], 3.0)];
        let report = match evaluate(&cases, 2, None) {
            Ok(report) => report,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(report.cases, 2);
        assert_eq!(report.hit_at_k, 1.0);
        assert_eq!(report.mrr, 1.0);
        assert_eq!(report.avg_latency_ms, 2.0);
        assert_eq!(report.p95_latency_ms, 3.0);
        assert_eq!(report.total_latency_ms, 4.0);
        assert!(report.regressions.is_empty());
    }

    #[test]
    fn mrr_and_hit_at_k_cutoff_are_distinct() {
        let cases = vec![
            case("a", &["x", "a"], 1.0), // rank 2 -> RR 0.5
            case("b", &["x", "a"], 1.0), // miss
        ];
        let k1 = match evaluate(&cases, 1, None) {
            Ok(report) => report,
            Err(error) => panic!("{error}"),
        };
        let k2 = match evaluate(&cases, 2, None) {
            Ok(report) => report,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(k1.hit_at_k, 0.0);
        assert_eq!(k2.hit_at_k, 0.5);
        assert_eq!(k2.mrr, 0.25);
    }

    #[test]
    fn per_language_breakdown_is_separate() {
        let mut zh = case("a", &["a"], 1.0);
        zh.language = "zh".into();
        let cases = vec![case("b", &["x"], 1.0), zh];
        let report = match evaluate(&cases, 1, None) {
            Ok(report) => report,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(report.per_language.len(), 2);
        assert_eq!(report.per_language["en"].hit_at_k, 0.0);
        assert_eq!(report.per_language["zh"].hit_at_k, 1.0);
    }

    #[test]
    fn regressions_are_detected_against_baseline() {
        let good = match evaluate(&[case("a", &["a"], 1.0)], 1, None) {
            Ok(report) => report,
            Err(error) => panic!("{error}"),
        };
        let bad = match evaluate(&[case("a", &["x"], 5.0)], 1, Some(&good)) {
            Ok(report) => report,
            Err(error) => panic!("{error}"),
        };
        let metrics: Vec<&str> = bad.regressions.iter().map(|r| r.metric.as_str()).collect();
        assert!(metrics.contains(&"hit_at_k"));
        assert!(metrics.contains(&"mrr"));
        assert!(metrics.contains(&"latency_ms"));
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert!(evaluate(&[], 5, None).is_err());
        assert!(evaluate(&[case("a", &["a"], 1.0)], 0, None).is_err());
        let empty_expected = case("", &["a"], 1.0);
        assert!(evaluate(&[empty_expected], 5, None).is_err());
    }

    #[test]
    fn from_case_preserves_identity() {
        let stored = EvalCase {
            id: 7,
            query: "how?".into(),
            expected_id: "doc.md".into(),
            language: "en".into(),
            note: String::new(),
        };
        let result = CaseResult::from_case(&stored, vec!["doc.md".into()], 2.5);
        assert_eq!(result.rank(), Some(1));
        assert_eq!(result.expected_id, "doc.md");
        assert_eq!(result.language, "en");
    }
}
