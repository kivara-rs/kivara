//! Retrieval primitives shared by storage and future HNSW layers:
//! Reciprocal Rank Fusion, cosine similarity and result types.

use serde::{Deserialize, Serialize};

use crate::error::{Result, StorageError};
use crate::filter::MetadataFilter;

/// Default Reciprocal Rank Fusion constant (`k`). Larger values dampen the
/// influence of top ranks; 60 is the standard from the RRF literature.
pub const DEFAULT_RRF_K: f64 = 60.0;

/// Distance/similarity metric used by the dense-vector lane of a collection.
///
/// Every metric returns a **higher-is-better** score so the rest of the
/// retrieval pipeline (ranking, RRF fusion, UI) stays metric-agnostic:
/// - [`Self::Cosine`] — cosine similarity in `[-1, 1]` (the historical default).
/// - [`Self::DotProduct`] — raw dot product (unnormalized magnitudes matter).
/// - [`Self::Euclidean`] — negative Euclidean distance (closer ⇒ greater).
///
/// The persisted HNSW graph stores L2-normalized vectors, so its traversal
/// order is equivalent for all three metrics; exact scores are recomputed
/// against the stored vectors with the configured metric.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistanceMetric {
    /// Cosine similarity (default, backward compatible with schema v4).
    #[default]
    Cosine,
    /// Raw dot product.
    DotProduct,
    /// Negative Euclidean distance.
    Euclidean,
}

impl DistanceMetric {
    /// Canonical string persisted in `collection_config`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::DotProduct => "dot_product",
            Self::Euclidean => "euclidean",
        }
    }

    /// Parses a metric name; unknown names fall back to [`Self::Cosine`].
    #[must_use]
    pub fn parse(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "dot" | "dot_product" | "dotproduct" => Self::DotProduct,
            "euclidean" | "l2" | "euclidian" => Self::Euclidean,
            _ => Self::Cosine,
        }
    }

    /// Computes the higher-is-better similarity of two equal-length vectors.
    ///
    /// # Errors
    /// Returns [`StorageError::InvalidEmbedding`] on a dimension mismatch.
    pub fn score(self, a: &[f32], b: &[f32]) -> Result<f32> {
        if a.len() != b.len() {
            return Err(StorageError::InvalidEmbedding(format!(
                "dimension mismatch: {} != {}",
                a.len(),
                b.len()
            ))
            .into());
        }
        match self {
            Self::Cosine => cosine_similarity(a, b),
            Self::DotProduct => {
                let mut dot = 0.0f32;
                for (x, y) in a.iter().zip(b.iter()) {
                    dot += x * y;
                }
                Ok(dot)
            }
            Self::Euclidean => {
                let mut squared = 0.0f32;
                for (x, y) in a.iter().zip(b.iter()) {
                    let delta = x - y;
                    squared += delta * delta;
                }
                Ok(-squared.sqrt())
            }
        }
    }
}

/// Which retrieval lane produced a hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchSource {
    /// BM25 full-text match (FTS5).
    Lexical,
    /// Dense vector similarity match.
    Vector,
    /// Entity-graph expansion match (knowledge-graph boost).
    Graph,
    /// RRF fusion of lexical and vector rankings.
    Hybrid,
}

impl SearchSource {
    /// Canonical string form (used by the CLI).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lexical => "lexical",
            Self::Vector => "vector",
            Self::Graph => "graph",
            Self::Hybrid => "hybrid",
        }
    }
}

/// Optional constraints applied to searches.
///
/// `embedding_model` only affects vector search (lexical search never reads
/// embeddings); `document_path` restricts results to a single document;
/// `collection` (`None` = every collection) scopes multi-tenant isolation;
/// `metadata` applies a [`MetadataFilter`] predicate against chunk metadata.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SearchFilter {
    /// Restrict results to this document path.
    pub document_path: Option<String>,
    /// Restrict vector search to embeddings produced by this model.
    pub embedding_model: Option<String>,
    /// Restrict results to this logical collection (schema v4). `None`
    /// searches all collections (the backward-compatible behavior).
    pub collection: Option<String>,
    /// Metadata predicate evaluated against chunk metadata.
    pub metadata: Option<MetadataFilter>,
    /// Vector similarity metric (default: cosine, backward compatible).
    pub metric: Option<DistanceMetric>,
}

/// One retrieved chunk with its score and provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    /// `chunks.id` of the hit.
    pub chunk_id: i64,
    /// Owning document id.
    pub document_id: i64,
    /// Document path as supplied at ingestion time.
    pub document_path: String,
    /// Logical collection of the owning document (schema v4).
    pub collection: String,
    /// Chunk position within the document.
    pub seq: i64,
    /// Chunk text.
    pub content: String,
    /// Joined heading hierarchy path (`"Guide / Setup / Linux"`).
    pub hierarchy_path: String,
    /// Chunk JSON metadata (kind, language, flags).
    pub metadata: serde_json::Value,
    /// Score; scale depends on [`SearchSource`]
    /// (lexical: `-bm25`, vector: cosine, hybrid: RRF — all higher-is-better).
    pub score: f32,
    /// Which lane produced this hit.
    pub source: SearchSource,
    /// 1-based PDF page number, when the source was paginated (schema v8).
    #[serde(default)]
    pub page_number: Option<u32>,
    /// Inclusive 1-based first line of the chunk (schema v8).
    #[serde(default)]
    pub line_start: Option<usize>,
    /// Inclusive 1-based last line of the chunk (schema v8).
    #[serde(default)]
    pub line_end: Option<usize>,
}

/// Fuse best-first ranked id lists with Reciprocal Rank Fusion.
///
/// Score of an id is `sum over lists of 1 / (k + rank + 1)`. Returns
/// `(id, fused_score)` sorted by descending score; ties break by ascending id
/// so results are deterministic.
///
/// # Errors
/// Returns [`StorageError::InvalidQuery`] if `k` is not finite and `> 0`.
pub fn rrf_fuse(rank_lists: &[&[i64]], k: f64) -> Result<Vec<(i64, f64)>> {
    if !k.is_finite() || k <= 0.0 {
        return Err(
            StorageError::InvalidQuery("rrf constant k must be finite and > 0".into()).into(),
        );
    }
    let mut scores: std::collections::HashMap<i64, f64> = std::collections::HashMap::new();
    for list in rank_lists {
        for (rank, id) in list.iter().enumerate() {
            *scores.entry(*id).or_insert(0.0) += 1.0 / (k + rank as f64 + 1.0);
        }
    }
    let mut fused: Vec<(i64, f64)> = scores.into_iter().collect();
    fused.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    Ok(fused)
}

/// Greedy Maximal Marginal Relevance reranking.
///
/// Starts with the top-scoring hit, then repeatedly picks the hit maximizing
/// `lambda * score - (1 - lambda) * max_similarity_to_selected`. With
/// `lambda = 1.0` the original relevance order is preserved; with
/// `lambda = 0.0` diversity dominates (near-duplicate chunks are suppressed
/// for cleaner LLM context windows). Ties break by ascending `chunk_id` for
/// deterministic output.
///
/// `similarity` computes cosine-ish similarity of two hits in `[0, 1]`.
pub fn mmr_rerank(
    hits: Vec<SearchHit>,
    lambda: f32,
    mut similarity: impl FnMut(&SearchHit, &SearchHit) -> f32,
) -> Vec<SearchHit> {
    if hits.len() <= 1 {
        return hits;
    }
    let lambda = lambda.clamp(0.0, 1.0);
    let mut pool = hits;
    let mut selected: Vec<SearchHit> = Vec::with_capacity(pool.len());
    selected.push(pool.remove(0));
    while !pool.is_empty() {
        let mut best_index = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (index, candidate) in pool.iter().enumerate() {
            let mmr = lambda * candidate.score
                - (1.0 - lambda) * max_similarity(&selected, candidate, &mut similarity);
            if mmr > best_score
                || (mmr == best_score && candidate.chunk_id < pool[best_index].chunk_id)
            {
                best_score = mmr;
                best_index = index;
            }
        }
        selected.push(pool.remove(best_index));
    }
    selected
}

fn max_similarity(
    selected: &[SearchHit],
    candidate: &SearchHit,
    similarity: &mut impl FnMut(&SearchHit, &SearchHit) -> f32,
) -> f32 {
    selected
        .iter()
        .map(|chosen| similarity(chosen, candidate))
        .fold(0.0f32, f32::max)
}

/// Cosine similarity of two equal-length vectors.
///
/// Zero-norm vectors yield `0.0`; the result is clamped to `[-1.0, 1.0]`.
///
/// # Errors
/// Returns [`StorageError::InvalidEmbedding`] when lengths differ.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(StorageError::InvalidEmbedding(format!(
            "dimension mismatch: {} != {}",
            a.len(),
            b.len()
        ))
        .into());
    }
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    if norm_a == 0.0 || norm_b == 0.0 {
        return Ok(0.0);
    }
    Ok((dot / (norm_a.sqrt() * norm_b.sqrt())).clamp(-1.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expect_ok<T, E: std::fmt::Debug>(result: std::result::Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(err) => panic!("expected success, got: {err:?}"),
        }
    }

    #[test]
    fn rrf_prefers_ids_present_in_multiple_lists() {
        // Ranks (0-based): id1: 1/61 + 1/62, id4: 1/61, id2: 1/62, id3 & id5: 1/63.
        let fused = expect_ok(rrf_fuse(&[&[1, 2, 3], &[4, 1, 5]], DEFAULT_RRF_K));
        let ids: Vec<i64> = fused.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, vec![1, 4, 2, 3, 5]);
        let top = fused[0];
        assert!((top.1 - (1.0 / 61.0 + 1.0 / 62.0)).abs() < 1e-12);
    }

    #[test]
    fn rrf_ties_break_by_id_for_determinism() {
        let fused = expect_ok(rrf_fuse(&[&[10, 20]], DEFAULT_RRF_K));
        assert_eq!(fused, vec![(10, 1.0 / 61.0), (20, 1.0 / 62.0)]);
    }

    #[test]
    fn rrf_rejects_non_positive_k() {
        assert!(rrf_fuse(&[&[1]], 0.0).is_err());
        assert!(rrf_fuse(&[&[1]], -1.0).is_err());
        assert!(rrf_fuse(&[&[1]], f64::NAN).is_err());
    }

    #[test]
    fn cosine_identical_orthogonal_and_opposite() {
        let a = [1.0, 2.0, 3.0];
        assert!((expect_ok(cosine_similarity(&a, &a)) - 1.0).abs() < 1e-6);
        assert!(expect_ok(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0])).abs() < 1e-6);
        assert!((expect_ok(cosine_similarity(&[1.0, 0.0], &[-1.0, 0.0])) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn cosine_zero_vector_yields_zero() {
        let score = expect_ok(cosine_similarity(&[0.0, 0.0], &[1.0, 2.0]));
        assert_eq!(score, 0.0);
    }

    #[test]
    fn cosine_dimension_mismatch_is_an_error() {
        assert!(cosine_similarity(&[1.0], &[1.0, 2.0]).is_err());
    }

    #[test]
    fn metric_parse_and_as_str_roundtrip() {
        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::DotProduct,
            DistanceMetric::Euclidean,
        ] {
            assert_eq!(DistanceMetric::parse(metric.as_str()), metric);
        }
        assert_eq!(DistanceMetric::parse("L2"), DistanceMetric::Euclidean);
        assert_eq!(DistanceMetric::parse("dot"), DistanceMetric::DotProduct);
        assert_eq!(DistanceMetric::parse("unknown"), DistanceMetric::Cosine);
        assert_eq!(DistanceMetric::default(), DistanceMetric::Cosine);
    }

    #[test]
    fn metrics_rank_near_vectors_above_far_vectors() {
        let query = [1.0, 0.0, 0.0];
        let near = [0.9, 0.1, 0.0];
        let far = [0.0, 1.0, 0.0];
        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::DotProduct,
            DistanceMetric::Euclidean,
        ] {
            let near_score = expect_ok(metric.score(&query, &near));
            let far_score = expect_ok(metric.score(&query, &far));
            assert!(
                near_score > far_score,
                "{metric:?}: {near_score} must beat {far_score}"
            );
        }
    }

    #[test]
    fn dot_product_keeps_magnitude_unlike_cosine() {
        let a = [1.0, 0.0];
        let small = [0.5, 0.0];
        let large = [4.0, 0.0];
        let cosine_small = expect_ok(DistanceMetric::Cosine.score(&a, &small));
        let cosine_large = expect_ok(DistanceMetric::Cosine.score(&a, &large));
        assert!((cosine_small - cosine_large).abs() < 1e-6);
        assert!(
            expect_ok(DistanceMetric::DotProduct.score(&a, &large))
                > expect_ok(DistanceMetric::DotProduct.score(&a, &small))
        );
    }

    #[test]
    fn euclidean_score_is_negative_distance_and_zero_for_identical() {
        let a = [1.0, 2.0];
        let b = [4.0, 6.0];
        let score = expect_ok(DistanceMetric::Euclidean.score(&a, &b));
        assert!((score + 5.0).abs() < 1e-6);
        assert_eq!(expect_ok(DistanceMetric::Euclidean.score(&a, &a)), 0.0);
    }

    #[test]
    fn metric_score_rejects_dimension_mismatch() {
        assert!(
            DistanceMetric::DotProduct
                .score(&[1.0], &[1.0, 2.0])
                .is_err()
        );
        assert!(
            DistanceMetric::Euclidean
                .score(&[1.0], &[1.0, 2.0])
                .is_err()
        );
    }
}
