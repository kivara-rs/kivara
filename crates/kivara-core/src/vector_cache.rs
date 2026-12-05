//! Bounded-RAM paged vector cache and streaming exact search fallback.
//!
//! HNSW graphs are fast but their in-memory representation grows with the
//! collection. When `max_hnsw_memory_bytes` is exceeded, storage switches to
//! a paged exact scan: at most a few decoded pages live in the LRU at once,
//! and only the best `k` `(id, score)` pairs are retained. Peak RAM is
//! therefore bounded by the configured budget regardless of corpus size.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use crate::error::{Result, StorageError};
use crate::search::DistanceMetric;

/// Per-vector overhead accounted for by the paged cache (chunk id + struct).
pub const VECTOR_RECORD_OVERHEAD: usize = 16;

/// One decoded vector row.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorRecord {
    /// `chunks.id` of the row.
    pub chunk_id: i64,
    /// Decoded f32 embedding.
    pub vector: Vec<f32>,
}

impl VectorRecord {
    /// Accounted memory footprint of the record.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.vector.len() * std::mem::size_of::<f32>() + VECTOR_RECORD_OVERHEAD
    }
}

/// A bounded page of decoded vectors.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorPage {
    records: Vec<VectorRecord>,
    bytes: usize,
}

impl VectorPage {
    /// Creates a page and computes its accounted size.
    #[must_use]
    pub fn new(records: Vec<VectorRecord>) -> Self {
        let bytes = records.iter().map(VectorRecord::bytes).sum();
        Self { records, bytes }
    }

    /// Decoded vectors of this page.
    #[must_use]
    pub fn records(&self) -> &[VectorRecord] {
        &self.records
    }

    /// Accounted bytes held by the page.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Number of rows in the page.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// `true` when the page is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

/// LRU cache of decoded vector pages.
#[derive(Debug)]
pub struct PagedVectorCache {
    max_bytes: usize,
    bytes: usize,
    /// Most recently used page is at the back.
    pages: VecDeque<(u64, VectorPage)>,
}

impl Default for PagedVectorCache {
    fn default() -> Self {
        Self::new(64 * 1024 * 1024)
    }
}

impl PagedVectorCache {
    /// Creates a cache with a hard memory budget. A zero budget caches nothing.
    #[must_use]
    pub const fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            bytes: 0,
            pages: VecDeque::new(),
        }
    }

    /// Configured budget in bytes.
    #[must_use]
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Currently cached bytes.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Number of cached pages.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pages.len()
    }

    /// `true` when no page is cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    /// Rows per page that fit in half the budget (leaving room for query
    /// buffers and the top-k heap). At least one row is returned.
    #[must_use]
    pub fn page_size(&self, dim: usize) -> usize {
        let per_row = dim.saturating_mul(std::mem::size_of::<f32>()) + VECTOR_RECORD_OVERHEAD;
        if per_row == 0 {
            return 1;
        }
        (self.max_bytes / 2 / per_row).max(1)
    }

    /// Looks up a page, promoting it to most-recently-used.
    pub fn get(&mut self, page_id: u64) -> Option<&VectorPage> {
        let position = self.pages.iter().position(|(id, _)| *id == page_id)?;
        let entry = self.pages.remove(position)?;
        self.pages.push_back(entry);
        self.pages.back().map(|(_, page)| page)
    }

    /// Inserts a page, evicting least-recently-used pages until it fits.
    /// Pages larger than the whole budget are dropped immediately.
    pub fn insert(&mut self, page_id: u64, page: VectorPage) {
        if page.bytes() > self.max_bytes {
            return;
        }
        if let Some(position) = self.pages.iter().position(|(id, _)| *id == page_id)
            && let Some((_, old)) = self.pages.remove(position)
        {
            self.bytes = self.bytes.saturating_sub(old.bytes());
        }
        while self.bytes + page.bytes() > self.max_bytes {
            let Some((_, old)) = self.pages.pop_front() else {
                break;
            };
            self.bytes = self.bytes.saturating_sub(old.bytes());
        }
        self.bytes += page.bytes();
        self.pages.push_back((page_id, page));
    }

    /// Drops all cached pages.
    pub fn clear(&mut self) {
        self.pages.clear();
        self.bytes = 0;
    }
}

/// Score pair used by the bounded top-k heap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoredId {
    /// Chunk id.
    pub id: i64,
    /// Higher-is-better score under the selected metric.
    pub score: f32,
}

impl Eq for ScoredId {}

impl Ord for ScoredId {
    fn cmp(&self, other: &Self) -> Ordering {
        // min-heap: worst retained score is at the root.
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for ScoredId {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Streaming exact top-k over an iterator of decoded vectors.
///
/// Memory is `O(k)` regardless of the number of rows. Query vectors must be
/// finite and non-empty; non-finite row scores are skipped.
///
/// # Errors
/// Fails on a non-finite/empty query or a row dimension mismatch.
pub fn streaming_top_k<'a, I>(
    rows: I,
    query: &[f32],
    metric: DistanceMetric,
    k: usize,
) -> Result<Vec<ScoredId>>
where
    I: IntoIterator<Item = (i64, &'a [f32])>,
{
    if query.is_empty() || query.iter().any(|value| !value.is_finite()) {
        return Err(StorageError::InvalidEmbedding(
            "query vector must be non-empty and finite".into(),
        )
        .into());
    }
    if k == 0 {
        return Ok(Vec::new());
    }
    let mut heap: BinaryHeap<ScoredId> = BinaryHeap::with_capacity(k.min(1024));
    for (id, vector) in rows {
        let score = metric.score(query, vector)?;
        if !score.is_finite() {
            continue;
        }
        if heap.len() < k {
            heap.push(ScoredId { id, score });
        } else if let Some(worst) = heap.peek()
            && score > worst.score
        {
            heap.pop();
            heap.push(ScoredId { id, score });
        }
    }
    let mut out: Vec<ScoredId> = heap.into_vec();
    out.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(id: u64, rows: usize, dim: usize) -> VectorPage {
        VectorPage::new(
            (0..rows)
                .map(|index| VectorRecord {
                    chunk_id: id as i64 * 100 + index as i64,
                    vector: vec![1.0; dim],
                })
                .collect(),
        )
    }

    #[test]
    fn lru_evicts_within_budget() {
        let mut cache = PagedVectorCache::new(400);
        cache.insert(1, page(1, 4, 4)); // 4 * (16+16) = 128
        cache.insert(2, page(2, 4, 4));
        cache.insert(3, page(3, 4, 4));
        assert!(cache.bytes() <= 400, "budget respected: {}", cache.bytes());
        assert_eq!(cache.len(), 3);
        // Promote page 1, then a large insert evicts the true LRU (page 2).
        assert!(cache.get(1).is_some());
        cache.insert(4, page(4, 4, 4));
        assert!(cache.get(2).is_none());
        assert!(cache.get(1).is_some());
        assert!(cache.bytes() <= 400);
    }

    #[test]
    fn oversized_page_is_dropped_and_zero_budget_caches_nothing() {
        let mut cache = PagedVectorCache::new(64);
        cache.insert(1, page(1, 100, 32));
        assert!(cache.is_empty());
        let mut zero = PagedVectorCache::new(0);
        zero.insert(1, page(1, 1, 4));
        assert!(zero.is_empty());
        assert_eq!(zero.page_size(4), 1);
    }

    #[test]
    fn reused_page_replaces_previous_value() {
        let mut cache = PagedVectorCache::new(1000);
        cache.insert(1, page(1, 2, 4));
        let before = cache.bytes();
        cache.insert(1, page(1, 3, 4));
        assert_eq!(cache.len(), 1);
        assert!(cache.bytes() > before);
        assert_eq!(cache.get(1).expect("page").len(), 3);
    }

    #[test]
    fn streaming_top_k_is_exact_for_all_metrics() {
        let rows = [
            (1i64, vec![1.0, 0.0]),
            (2, vec![0.9, 0.1]),
            (3, vec![0.0, 1.0]),
            (4, vec![0.8, 0.2]),
        ];
        let query = [1.0f32, 0.0];
        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::DotProduct,
            DistanceMetric::Euclidean,
        ] {
            let mut expected: Vec<ScoredId> = rows
                .iter()
                .map(|(id, vector)| ScoredId {
                    id: *id,
                    score: metric.score(&query, vector).expect("score"),
                })
                .collect();
            expected.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
            expected.truncate(2);
            let actual = streaming_top_k(
                rows.iter().map(|(id, vector)| (*id, vector.as_slice())),
                &query,
                metric,
                2,
            )
            .expect("top-k");
            assert_eq!(actual, expected, "metric {metric:?}");
        }
    }

    #[test]
    fn streaming_rejects_bad_inputs_and_tolerates_bad_rows() {
        assert!(streaming_top_k(Vec::new(), &[], DistanceMetric::Cosine, 1).is_err());
        assert!(streaming_top_k(Vec::new(), &[f32::NAN], DistanceMetric::Cosine, 1).is_err());
        assert!(
            streaming_top_k(Vec::new(), &[1.0], DistanceMetric::Cosine, 0)
                .expect("k=0")
                .is_empty()
        );
        let rows = [(1i64, vec![1.0, 0.0]), (2, vec![0.5])];
        assert!(
            streaming_top_k(
                rows.iter().map(|(id, vector)| (*id, vector.as_slice())),
                &[1.0, 0.0],
                DistanceMetric::Cosine,
                1
            )
            .is_err()
        );
    }
}
