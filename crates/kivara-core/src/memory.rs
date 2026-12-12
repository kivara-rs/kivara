//! Platform-neutral, in-memory RAG bundle (no SQLite, no filesystem, no OS
//! dependencies). This is the engine used by `kivara-wasm` in browsers and at
//! the edge, and can also be used for pure in-process experiments.
//!
//! It implements structure-aware chunking, BM25 lexical search, dense vector
//! search with configurable [`DistanceMetric`], metadata filtering and RRF
//! fusion. Bundles serialize to/from a compact byte buffer so they can be
//! created from a `Uint8Array` and exported back without a file system.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::chunker::{AutoChunker, Chunker, ChunkerConfig};
use crate::error::{Result, StorageError};
use crate::filter::MetadataFilter;
use crate::privacy::Visibility;
use crate::search::{
    DEFAULT_RRF_K, DistanceMetric, SearchFilter, SearchHit, SearchSource, rrf_fuse,
};

/// File-format magic for serialized in-memory bundles.
pub const MEMORY_MAGIC: &[u8; 4] = b"KVM1";

/// One in-memory chunk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryChunk {
    /// Stable chunk id (dense, 1-based).
    pub id: i64,
    /// Owning document path.
    pub document_path: String,
    /// Logical collection.
    pub collection: String,
    /// Position within the document.
    pub seq: usize,
    /// Text content.
    pub content: String,
    /// Joined heading hierarchy.
    pub hierarchy_path: Vec<String>,
    /// Free-form metadata.
    pub metadata: Value,
    /// Optional dense embedding.
    pub vector: Option<Vec<f32>>,
    /// Chunk sensitivity.
    pub visibility: Visibility,
}

/// Serializable on-disk/in-byte-buffer representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct MemoryBundleData {
    chunks: Vec<MemoryChunk>,
    next_id: i64,
}

/// An in-memory embedded RAG bundle.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MemoryBundle {
    chunks: Vec<MemoryChunk>,
    next_id: i64,
}

/// Aggregate counters of a [`MemoryBundle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryStats {
    /// Number of chunks.
    pub chunks: usize,
    /// Number of distinct documents.
    pub documents: usize,
    /// Number of chunks with a dense vector.
    pub vectors: usize,
    /// Number of private chunks.
    pub private: usize,
    /// Number of distinct collections.
    pub collections: usize,
}

fn tokens(text: &str) -> Vec<String> {
    text.split(|ch: char| !ch.is_alphanumeric())
        .filter(|token| token.chars().count() >= 2)
        .map(str::to_lowercase)
        .collect()
}

fn l2_normalize(vector: &mut [f32]) {
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 && norm.is_finite() {
        for value in vector {
            *value /= norm;
        }
    }
}

/// Deterministic token estimate for one text (words or `chars / 4`, whichever
/// is larger). Used by the WASM cost-estimation helper.
#[must_use]
pub fn token_count(text: &str) -> u64 {
    let chars = text.chars().count() as u64;
    let words = text.split_whitespace().count() as u64;
    words.max(chars.div_ceil(4))
}

impl MemoryBundle {
    /// Creates an empty bundle.
    #[must_use]
    pub fn new() -> Self {
        Self {
            chunks: Vec::new(),
            next_id: 1,
        }
    }

    /// Adds a document by chunking `text` with the default structure-aware
    /// chunker, returning the ids of the created chunks.
    ///
    /// Inline `<!-- kivara:private -->` directives are honored: private
    /// chunks stay in the bundle but are excluded from vector/lexical search
    /// when `public_only` filters are applied.
    ///
    /// # Errors
    /// Fails when the chunker cannot segment the text.
    pub fn add_document(&mut self, path: &str, collection: &str, text: &str) -> Result<Vec<i64>> {
        if path.trim().is_empty() {
            return Err(StorageError::InvalidPath("document path must not be empty".into()).into());
        }
        let chunker = AutoChunker::new(ChunkerConfig::default());
        let mut chunks = chunker.chunk(text)?;
        let _ = crate::privacy::annotate_markers(&mut chunks);
        let mut ids = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let id = self.next_id;
            self.next_id += 1;
            let visibility = Visibility::from_metadata(&chunk.metadata);
            self.chunks.push(MemoryChunk {
                id,
                document_path: path.to_string(),
                collection: if collection.trim().is_empty() {
                    "default".to_string()
                } else {
                    collection.to_string()
                },
                seq: chunk.seq,
                content: chunk.content,
                hierarchy_path: chunk.hierarchy_path,
                metadata: chunk.metadata,
                vector: None,
                visibility,
            });
            ids.push(id);
        }
        Ok(ids)
    }

    /// Adds a pre-chunked text slice (useful for JS callers that already have
    /// their own segmentation).
    ///
    /// # Errors
    /// Fails on an empty path or when `parts` is empty.
    pub fn add_chunks(&mut self, path: &str, collection: &str, parts: &[&str]) -> Result<Vec<i64>> {
        if path.trim().is_empty() || parts.is_empty() {
            return Err(StorageError::InvalidPath(
                "document path and at least one chunk are required".into(),
            )
            .into());
        }
        let collection = if collection.trim().is_empty() {
            "default"
        } else {
            collection
        };
        let mut ids = Vec::with_capacity(parts.len());
        for (seq, part) in parts.iter().enumerate() {
            if part.trim().is_empty() {
                continue;
            }
            let id = self.next_id;
            self.next_id += 1;
            self.chunks.push(MemoryChunk {
                id,
                document_path: path.to_string(),
                collection: collection.to_string(),
                seq,
                content: (*part).to_string(),
                hierarchy_path: Vec::new(),
                metadata: Value::Object(serde_json::Map::new()),
                vector: None,
                visibility: Visibility::Public,
            });
            ids.push(id);
        }
        Ok(ids)
    }

    /// Attaches a dense vector to a chunk.
    ///
    /// # Errors
    /// Fails on an unknown chunk id, an empty vector or non-finite values.
    pub fn set_embedding(&mut self, chunk_id: i64, vector: &[f32]) -> Result<()> {
        if vector.is_empty() || vector.iter().any(|value| !value.is_finite()) {
            return Err(StorageError::InvalidEmbedding(
                "vector must be non-empty and finite".into(),
            )
            .into());
        }
        let Some(chunk) = self.chunks.iter_mut().find(|chunk| chunk.id == chunk_id) else {
            return Err(StorageError::ChunkNotFound(chunk_id.to_string()).into());
        };
        chunk.vector = Some(vector.to_vec());
        Ok(())
    }

    /// Number of chunks.
    #[must_use]
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    /// Whether the bundle is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Aggregate counters.
    #[must_use]
    pub fn stats(&self) -> MemoryStats {
        let mut documents = std::collections::BTreeSet::new();
        let mut collections = std::collections::BTreeSet::new();
        let mut vectors = 0usize;
        let mut private = 0usize;
        for chunk in &self.chunks {
            documents.insert(chunk.document_path.as_str());
            collections.insert(chunk.collection.as_str());
            if chunk.vector.is_some() {
                vectors += 1;
            }
            if chunk.visibility == Visibility::Private {
                private += 1;
            }
        }
        MemoryStats {
            chunks: self.chunks.len(),
            documents: documents.len(),
            vectors,
            private,
            collections: collections.len(),
        }
    }

    /// Returns a public-only view suitable for the static HTML exporter.
    ///
    /// Private chunks are omitted entirely. The tuple is
    /// `(id, path, collection, seq, content, hierarchy, metadata, vector)`.
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn public_html_chunks(
        &self,
    ) -> Vec<(
        i64,
        String,
        String,
        i64,
        String,
        String,
        Value,
        Option<Vec<f32>>,
    )> {
        self.chunks
            .iter()
            .filter(|chunk| chunk.visibility == Visibility::Public)
            .map(|chunk| {
                (
                    chunk.id,
                    chunk.document_path.clone(),
                    chunk.collection.clone(),
                    chunk.seq as i64,
                    chunk.content.clone(),
                    chunk.hierarchy_path.join(" / "),
                    chunk.metadata.clone(),
                    chunk.vector.clone(),
                )
            })
            .collect()
    }

    /// Serializes the bundle into a portable byte buffer (`KVM1` + JSON).
    ///
    /// # Errors
    /// Fails on JSON serialization errors.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let data = MemoryBundleData {
            chunks: self.chunks.clone(),
            next_id: self.next_id,
        };
        let json = serde_json::to_vec(&data)?;
        let mut out = Vec::with_capacity(MEMORY_MAGIC.len() + json.len());
        out.extend_from_slice(MEMORY_MAGIC);
        out.extend_from_slice(&json);
        Ok(out)
    }

    /// Restores a bundle from a byte buffer produced by [`Self::to_bytes`].
    ///
    /// # Errors
    /// Fails on a bad magic, invalid UTF-8/JSON or an inconsistent id counter.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < MEMORY_MAGIC.len() || &bytes[..MEMORY_MAGIC.len()] != MEMORY_MAGIC {
            return Err(StorageError::InvalidIndex("bad memory bundle magic".into()).into());
        }
        let data: MemoryBundleData = serde_json::from_slice(&bytes[MEMORY_MAGIC.len()..])?;
        if data.next_id < 1 {
            return Err(StorageError::InvalidIndex("invalid id counter".into()).into());
        }
        Ok(Self {
            chunks: data.chunks,
            next_id: data.next_id,
        })
    }

    fn candidates<'a>(&'a self, filter: Option<&'a SearchFilter>) -> Vec<&'a MemoryChunk> {
        self.chunks
            .iter()
            .filter(|chunk| chunk.visibility == Visibility::Public)
            .filter(|chunk| {
                let Some(filter) = filter else { return true };
                filter
                    .document_path
                    .as_ref()
                    .is_none_or(|path| path == &chunk.document_path)
                    && filter
                        .collection
                        .as_ref()
                        .is_none_or(|collection| collection == &chunk.collection)
                    && filter
                        .metadata
                        .as_ref()
                        .is_none_or(|predicate: &MetadataFilter| predicate.matches(&chunk.metadata))
            })
            .collect()
    }

    fn hit(chunk: &MemoryChunk, score: f32, source: SearchSource) -> SearchHit {
        SearchHit {
            chunk_id: chunk.id,
            document_id: 0,
            document_path: chunk.document_path.clone(),
            collection: chunk.collection.clone(),
            seq: chunk.seq as i64,
            content: chunk.content.clone(),
            hierarchy_path: chunk.hierarchy_path.join(" / "),
            metadata: chunk.metadata.clone(),
            score,
            source,
            page_number: None,
            line_start: None,
            line_end: None,
        }
    }

    /// BM25 lexical search over public chunks.
    ///
    /// # Errors
    /// Fails on an empty query.
    pub fn search_lexical(
        &self,
        query: &str,
        limit: usize,
        filter: Option<&SearchFilter>,
    ) -> Result<Vec<SearchHit>> {
        let query_tokens = tokens(query);
        if query_tokens.is_empty() {
            return Ok(Vec::new());
        }
        let candidates = self.candidates(filter);
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let mut term_freqs: Vec<HashMap<String, usize>> = Vec::with_capacity(candidates.len());
        let mut lengths: Vec<usize> = Vec::with_capacity(candidates.len());
        let mut doc_freq: HashMap<String, usize> = HashMap::new();
        for chunk in &candidates {
            let mut tf: HashMap<String, usize> = HashMap::new();
            let chunk_tokens = tokens(&chunk.content);
            for token in &chunk_tokens {
                *tf.entry(token.clone()).or_insert(0) += 1;
            }
            for key in tf.keys() {
                *doc_freq.entry(key.clone()).or_insert(0) += 1;
            }
            lengths.push(chunk_tokens.len());
            term_freqs.push(tf);
        }
        let total: usize = lengths.iter().sum();
        let avgdl = total as f64 / candidates.len() as f64;
        let n = candidates.len() as f64;
        let unique_query: Vec<String> = {
            let mut seen = std::collections::BTreeSet::new();
            query_tokens
                .iter()
                .filter(|token| seen.insert(token.as_str()))
                .cloned()
                .collect()
        };
        let mut scored: Vec<(usize, f64)> = Vec::new();
        for (index, tf) in term_freqs.iter().enumerate() {
            let mut score = 0.0f64;
            for term in &unique_query {
                let Some(&freq) = tf.get(term) else { continue };
                let df = *doc_freq.get(term).unwrap_or(&0) as f64;
                let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
                let dl = lengths[index] as f64;
                score += idf * (freq as f64 * 2.2)
                    / (freq as f64 + 1.2 * (0.25 + 0.75 * dl / avgdl.max(1.0)));
            }
            if score > 0.0 {
                scored.push((index, score));
            }
        }
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        scored.truncate(limit.clamp(1, 10_000));
        Ok(scored
            .into_iter()
            .map(|(index, score)| Self::hit(candidates[index], score as f32, SearchSource::Lexical))
            .collect())
    }

    /// Dense vector search with the configured metric.
    ///
    /// # Errors
    /// Fails on a dimension mismatch (skipped rather than fatal per chunk) or
    /// an empty query vector.
    pub fn search_vector(
        &self,
        vector: &[f32],
        limit: usize,
        filter: Option<&SearchFilter>,
        metric: DistanceMetric,
    ) -> Result<Vec<SearchHit>> {
        if vector.is_empty() {
            return Ok(Vec::new());
        }
        let candidates = self.candidates(filter);
        let mut scored: Vec<(usize, f32)> = Vec::new();
        for (index, chunk) in candidates.iter().enumerate() {
            let Some(stored) = &chunk.vector else {
                continue;
            };
            if stored.len() != vector.len() {
                continue;
            }
            let mut query = vector.to_vec();
            let mut target = stored.clone();
            if metric == DistanceMetric::Cosine {
                l2_normalize(&mut query);
                l2_normalize(&mut target);
            }
            if let Ok(score) = metric.score(&query, &target) {
                scored.push((index, score));
            }
        }
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        scored.truncate(limit.clamp(1, 10_000));
        Ok(scored
            .into_iter()
            .map(|(index, score)| Self::hit(candidates[index], score, SearchSource::Vector))
            .collect())
    }

    /// Hybrid BM25 + vector search fused with RRF.
    ///
    /// # Errors
    /// Fails when fusion parameters are invalid.
    pub fn search_hybrid(
        &self,
        query: &str,
        query_vector: Option<&[f32]>,
        limit: usize,
        filter: Option<&SearchFilter>,
    ) -> Result<Vec<SearchHit>> {
        let fetch = limit.clamp(1, 10_000).saturating_mul(4).max(16);
        let lexical = self.search_lexical(query, fetch, filter)?;
        let metric = filter.and_then(|f| f.metric).unwrap_or_default();
        let vector = match query_vector {
            Some(vector) => self.search_vector(vector, fetch, filter, metric)?,
            None => Vec::new(),
        };
        if vector.is_empty() {
            let mut hits = lexical;
            hits.truncate(limit.clamp(1, 10_000));
            return Ok(hits);
        }
        let lexical_ids: Vec<i64> = lexical.iter().map(|hit| hit.chunk_id).collect();
        let vector_ids: Vec<i64> = vector.iter().map(|hit| hit.chunk_id).collect();
        let fused = rrf_fuse(&[&lexical_ids, &vector_ids], DEFAULT_RRF_K)?;
        let mut all: HashMap<i64, SearchHit> = HashMap::new();
        for hit in lexical.into_iter().chain(vector) {
            all.entry(hit.chunk_id).or_insert(hit);
        }
        let mut out = Vec::new();
        for (id, score) in fused.into_iter().take(limit.clamp(1, 10_000)) {
            if let Some(mut hit) = all.remove(&id) {
                hit.score = score as f32;
                hit.source = SearchSource::Hybrid;
                out.push(hit);
            }
        }
        Ok(out)
    }

    /// Applies a natural-language filter string to a hybrid query.
    ///
    /// # Errors
    /// Fails on an unparseable filter or a retrieval error.
    pub fn search_with_natural_filter(
        &self,
        query: &str,
        rule: &str,
        limit: usize,
    ) -> Result<Vec<SearchHit>> {
        let parsed = crate::nlfilter::parse_natural_filter(rule)?;
        let filter = SearchFilter {
            metadata: Some(parsed.filter),
            ..SearchFilter::default()
        };
        self.search_hybrid(query, None, limit, Some(&filter))
    }
}

// ---------------------------------------------------------------------------
// Agentic episodic memory
// ---------------------------------------------------------------------------

/// Default exponential decay rate (per day) for an episode.
pub const DEFAULT_DECAY_RATE: f64 = 0.01;

/// Default trust multiplier for a newly remembered episode.
pub const DEFAULT_TRUST_LEVEL: f64 = 0.5;

/// Maximum characters accepted for one episode's content.
pub const MAX_EPISODE_CHARS: usize = 64 * 1024;

/// Maximum number of episodes retained in one in-memory store.
pub const MAX_EPISODES: usize = 100_000;

fn invalid_state(message: impl Into<String>) -> crate::error::KivaraError {
    crate::error::KivaraError::Storage(crate::error::StorageError::InvalidBundleState(
        message.into(),
    ))
}

fn clamp_unit(value: f64, fallback: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        fallback
    }
}

fn token_set(text: &str) -> std::collections::BTreeSet<String> {
    tokens(text).into_iter().collect()
}

fn overlap(
    left: &std::collections::BTreeSet<String>,
    right: &std::collections::BTreeSet<String>,
) -> f64 {
    if left.is_empty() || right.is_empty() {
        return 0.0;
    }
    let intersection = left.intersection(right).count() as f64;
    intersection / (left.len() + right.len() - left.intersection(right).count()) as f64
}

/// One remembered agent episode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryEntry {
    /// Stable row id.
    pub id: i64,
    /// Session/conversation identifier grouping related episodes.
    pub episode_id: String,
    /// Episode content (observation, summary or tool result).
    pub content: String,
    /// Static importance in `0..=1`.
    pub importance: f64,
    /// Exponential decay rate per day.
    pub decay_rate: f64,
    /// Trust multiplier in `0..=1`.
    pub trust_level: f64,
    /// Creation time (unix seconds).
    pub created_at: i64,
    /// Last access time (unix seconds).
    pub last_accessed: i64,
    /// Number of recalls that touched this episode.
    pub access_count: u64,
    /// Free-form metadata.
    pub metadata: Value,
}

impl MemoryEntry {
    /// Creates a validated episode.
    ///
    /// # Errors
    /// Fails on empty content or oversize content.
    pub fn new(
        id: i64,
        episode_id: &str,
        content: &str,
        importance: f64,
        decay_rate: f64,
        trust_level: f64,
        now: i64,
    ) -> Result<Self, crate::error::KivaraError> {
        if content.trim().is_empty() || content.chars().count() > MAX_EPISODE_CHARS {
            return Err(invalid_state(
                "episode content must be non-empty and bounded",
            ));
        }
        if !decay_rate.is_finite() || decay_rate < 0.0 || decay_rate > 1.0 {
            return Err(invalid_state("decay_rate must be finite within 0..=1"));
        }
        Ok(Self {
            id,
            episode_id: episode_id.to_string(),
            content: content.to_string(),
            importance: clamp_unit(importance, 0.5),
            decay_rate,
            trust_level: clamp_unit(trust_level, DEFAULT_TRUST_LEVEL),
            created_at: now,
            last_accessed: now,
            access_count: 0,
            metadata: Value::Object(serde_json::Map::new()),
        })
    }

    /// Age of this episode in whole days.
    #[must_use]
    pub fn age_days(&self, now: i64) -> f64 {
        (now.saturating_sub(self.created_at).max(0) as f64) / 86_400.0
    }

    /// Exponential recency factor in `0..=1`.
    #[must_use]
    pub fn recency(&self, now: i64) -> f64 {
        (-self.decay_rate * self.age_days(now))
            .exp()
            .clamp(0.0, 1.0)
    }

    /// Long-term value independent of the current query.
    #[must_use]
    pub fn value(&self, now: i64) -> f64 {
        self.recency(now) * self.importance * self.trust_level
    }

    /// `recency × importance × trust × relevance` scoring for one recall.
    #[must_use]
    pub fn score(&self, now: i64, relevance: f64) -> f64 {
        self.value(now) * (0.2 + 0.8 * clamp_unit(relevance, 0.0))
    }

    /// Records one access.
    pub fn touch(&mut self, now: i64) {
        self.last_accessed = now;
        self.access_count = self.access_count.saturating_add(1);
    }
}

/// One recalled episode with its decayed score.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoredEpisode {
    /// The episode.
    pub entry: MemoryEntry,
    /// Token-overlap relevance of the query.
    pub relevance: f64,
    /// Final time-decayed score.
    pub score: f64,
}

/// Result of memory consolidation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsolidationOutcome {
    /// Episodes remaining after consolidation.
    pub remaining: usize,
    /// Duplicate/near-duplicate episodes merged away.
    pub merged: usize,
}

/// Platform-neutral episodic memory store (used by SQLite, WASM and edge).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EpisodicMemory {
    entries: Vec<MemoryEntry>,
    next_id: i64,
}

impl EpisodicMemory {
    /// Creates an empty store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            next_id: 1,
        }
    }

    /// Number of stored episodes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the store is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// All episodes in insertion order.
    #[must_use]
    pub fn entries(&self) -> &[MemoryEntry] {
        &self.entries
    }

    /// Remembers one episode, returning its id.
    ///
    /// # Errors
    /// Fails on invalid content, invalid decay rate or capacity exhaustion.
    pub fn remember(
        &mut self,
        episode_id: &str,
        content: &str,
        importance: f64,
        decay_rate: f64,
        trust_level: f64,
        now: i64,
    ) -> Result<i64, crate::error::KivaraError> {
        if self.entries.len() >= MAX_EPISODES {
            return Err(invalid_state("episodic memory capacity exceeded"));
        }
        let id = self.next_id;
        let entry = MemoryEntry::new(
            id,
            episode_id,
            content,
            importance,
            decay_rate,
            trust_level,
            now,
        )?;
        self.entries.push(entry);
        self.next_id = self.next_id.saturating_add(1);
        Ok(id)
    }

    /// Recalls episodes by `recency × importance × trust × relevance`.
    #[must_use]
    pub fn recall(&self, query: &str, limit: usize, now: i64) -> Vec<ScoredEpisode> {
        let query_tokens = token_set(query);
        let mut scored: Vec<ScoredEpisode> = self
            .entries
            .iter()
            .map(|entry| {
                let relevance = overlap(&query_tokens, &token_set(&entry.content));
                let score = entry.score(now, relevance);
                ScoredEpisode {
                    entry: entry.clone(),
                    relevance,
                    score,
                }
            })
            .collect();
        scored.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.entry.id.cmp(&right.entry.id))
        });
        scored.truncate(limit.clamp(1, MAX_EPISODES));
        scored
    }

    /// Marks one episode as accessed.
    pub fn touch(&mut self, id: i64, now: i64) -> bool {
        match self.entries.iter_mut().find(|entry| entry.id == id) {
            Some(entry) => {
                entry.touch(now);
                true
            }
            None => false,
        }
    }

    /// Merges near-duplicate episodes within the same `episode_id`.
    ///
    /// The older/lower-value duplicate is removed; its access count and
    /// importance are folded into the survivor. Deterministic and `O(n²)` over
    /// a bounded [`MAX_EPISODES`] store.
    #[must_use]
    pub fn consolidate(&mut self, threshold: f64, now: i64) -> ConsolidationOutcome {
        let threshold = threshold.clamp(0.0, 1.0);
        let mut removed = vec![false; self.entries.len()];
        let mut merged = 0usize;
        for i in 0..self.entries.len() {
            if removed[i] {
                continue;
            }
            let left_tokens = token_set(&self.entries[i].content);
            for j in (i + 1)..self.entries.len() {
                if removed[j] || self.entries[i].episode_id != self.entries[j].episode_id {
                    continue;
                }
                let right_tokens = token_set(&self.entries[j].content);
                if overlap(&left_tokens, &right_tokens) < threshold {
                    continue;
                }
                let left_value = self.entries[i].value(now);
                let right_value = self.entries[j].value(now);
                let (keep, drop) = if left_value >= right_value {
                    (i, j)
                } else {
                    (j, i)
                };
                let access_count =
                    self.entries[keep].access_count + self.entries[drop].access_count;
                let importance = self.entries[keep]
                    .importance
                    .max(self.entries[drop].importance);
                let last_accessed = self.entries[keep]
                    .last_accessed
                    .max(self.entries[drop].last_accessed);
                let entry = &mut self.entries[keep];
                entry.access_count = access_count;
                entry.importance = importance;
                entry.last_accessed = last_accessed;
                removed[drop] = true;
                merged += 1;
                if drop == i {
                    break;
                }
            }
        }
        let mut index = 0usize;
        self.entries.retain(|_| {
            let keep = !removed[index];
            index += 1;
            keep
        });
        ConsolidationOutcome {
            remaining: self.entries.len(),
            merged,
        }
    }

    /// Drops stale, low-value episodes. Returns the number removed.
    #[must_use]
    pub fn prune_stale(&mut self, max_age_days: f64, min_value: f64, now: i64) -> usize {
        let before = self.entries.len();
        self.entries
            .retain(|entry| entry.age_days(now) <= max_age_days || entry.value(now) >= min_value);
        before - self.entries.len()
    }
}

// ---------------------------------------------------------------------------
// Adaptive index pruning (dry-run preview + approval-gated execution)
// ---------------------------------------------------------------------------

/// Policy that decides which low-value chunks are pruning candidates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrunePolicy {
    /// Maximum number of candidates in a preview.
    pub max_candidates: usize,
    /// Include chunks whose content duplicates another chunk.
    pub include_duplicates: bool,
    /// Include chunks with no dense embedding.
    pub include_unembedded: bool,
    /// Chunks shorter than this are considered low-value.
    pub max_short_char_len: usize,
    /// Only chunks with a computed value at or below this are candidates.
    pub min_value: f64,
}

impl Default for PrunePolicy {
    fn default() -> Self {
        Self {
            max_candidates: 1_000,
            include_duplicates: true,
            include_unembedded: true,
            max_short_char_len: 24,
            min_value: 0.35,
        }
    }
}

/// One pruning candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PruneCandidate {
    /// Chunk row id.
    pub chunk_id: i64,
    /// Why this chunk is low-value.
    pub reason: String,
    /// Computed value (lower is more prunable).
    pub value: f64,
    /// Estimated bytes reclaimed.
    pub byte_size: i64,
}

/// Dry-run preview returned before any destructive action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrunePreview {
    /// Candidates proposed for removal.
    pub candidates: Vec<PruneCandidate>,
    /// Total low-value chunks found (may exceed `candidates`).
    pub total: usize,
    /// Estimated bytes reclaimed by deleting the candidates.
    pub estimated_reclaimed_bytes: i64,
    /// Opaque token required by the confirmed execution.
    pub approval_token: String,
    /// Always `true`: execution requires explicit user approval.
    pub requires_approval: bool,
    /// Preview creation timestamp (unix seconds).
    pub created_at: i64,
}

/// Result of a confirmed prune.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PruneOutcome {
    /// Chunks actually deleted.
    pub removed: usize,
    /// Estimated bytes reclaimed.
    pub reclaimed_bytes: i64,
    /// Token that authorized the execution.
    pub token: String,
}

/// Deterministic approval token derived from the candidate id set.
#[must_use]
pub fn approval_token(candidate_ids: &[i64], created_at: i64) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"kivara-prune-v1");
    hasher.update(&created_at.to_le_bytes());
    for id in candidate_ids {
        hasher.update(&id.to_le_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

/// Applies policy bounds to a raw candidate list for a dry-run preview.
#[must_use]
pub fn plan_prune(candidates: &[PruneCandidate], policy: &PrunePolicy) -> Vec<PruneCandidate> {
    let mut selected: Vec<PruneCandidate> = candidates
        .iter()
        .filter(|candidate| candidate.value <= policy.min_value)
        .cloned()
        .collect();
    selected.sort_by(|left, right| {
        left.value
            .total_cmp(&right.value)
            .then_with(|| left.chunk_id.cmp(&right.chunk_id))
    });
    selected.truncate(policy.max_candidates.clamp(1, 100_000));
    selected
}

#[cfg(test)]
mod multimodal_memory_tests {
    use super::*;

    const NOW: i64 = 1_700_000_000;

    #[test]
    fn time_decay_reduces_score_with_age() {
        let entry =
            MemoryEntry::new(1, "ep", "retry policy notes", 1.0, 0.05, 1.0, NOW).expect("entry");
        let fresh = entry.score(NOW, 1.0);
        let old = entry.score(NOW + 30 * 86_400, 1.0);
        assert!(fresh > old);
        assert!(old > 0.0);
        assert!(entry.recency(NOW) > 0.99);
    }

    #[test]
    fn importance_and_trust_scale_the_score() {
        let high = MemoryEntry::new(1, "ep", "same content", 1.0, 0.0, 1.0, NOW).expect("high");
        let low = MemoryEntry::new(2, "ep", "same content", 0.2, 0.0, 0.2, NOW).expect("low");
        assert!(high.score(NOW, 1.0) > low.score(NOW, 1.0) * 5.0);
    }

    #[test]
    fn recall_ranks_relevant_recent_episodes_first() {
        let mut memory = EpisodicMemory::new();
        let _ = memory
            .remember("session", "unrelated sports report", 1.0, 0.01, 1.0, NOW)
            .expect("remember");
        let _ = memory
            .remember(
                "session",
                "retry policy and backoff details",
                1.0,
                0.01,
                1.0,
                NOW,
            )
            .expect("remember");
        let recalled = memory.recall("retry backoff policy", 2, NOW);
        assert_eq!(recalled.len(), 2);
        assert!(recalled[0].entry.content.contains("retry policy"));
        assert!(recalled[0].score > recalled[1].score);
        assert!(memory.touch(recalled[0].entry.id, NOW + 10));
        assert_eq!(memory.entries()[1].access_count, 1);
    }

    #[test]
    fn consolidation_merges_near_duplicates() {
        let mut memory = EpisodicMemory::new();
        let _ = memory
            .remember("session", "the quick brown fox jumps", 0.4, 0.0, 1.0, NOW)
            .expect("remember");
        let _ = memory
            .remember("session", "the quick brown fox jumps", 0.9, 0.0, 1.0, NOW)
            .expect("remember");
        let _ = memory
            .remember(
                "session",
                "completely different content",
                0.5,
                0.0,
                1.0,
                NOW,
            )
            .expect("remember");
        let outcome = memory.consolidate(0.8, NOW);
        assert_eq!(outcome.merged, 1);
        assert_eq!(outcome.remaining, 2);
        assert!(memory.entries().iter().any(|entry| entry.importance >= 0.9));
    }

    #[test]
    fn stale_low_value_episodes_are_pruned() {
        let mut memory = EpisodicMemory::new();
        let _ = memory
            .remember("session", "stale note", 0.1, 0.5, 0.1, NOW)
            .expect("remember");
        let _ = memory
            .remember("session", "fresh important note", 1.0, 0.0, 1.0, NOW)
            .expect("remember");
        let removed = memory.prune_stale(1.0, 0.5, NOW + 10 * 86_400);
        assert_eq!(removed, 1);
        assert_eq!(memory.len(), 1);
    }

    #[test]
    fn prune_preview_requires_approval_token() {
        let candidates = vec![
            PruneCandidate {
                chunk_id: 7,
                reason: "duplicate".into(),
                value: 0.2,
                byte_size: 100,
            },
            PruneCandidate {
                chunk_id: 8,
                reason: "unembedded".into(),
                value: 0.1,
                byte_size: 50,
            },
            PruneCandidate {
                chunk_id: 9,
                reason: "high value".into(),
                value: 0.9,
                byte_size: 10,
            },
        ];
        let policy = PrunePolicy {
            max_candidates: 10,
            ..PrunePolicy::default()
        };
        let planned = plan_prune(&candidates, &policy);
        assert_eq!(planned.len(), 2);
        assert_eq!(planned[0].chunk_id, 8);
        let ids: Vec<i64> = planned.iter().map(|candidate| candidate.chunk_id).collect();
        let token = approval_token(&ids, NOW);
        assert_eq!(token, approval_token(&ids, NOW));
        assert_eq!(ids, vec![8, 7]);
        // Order and timestamp are both part of the approval token.
        assert_ne!(token, approval_token(&[7, 8], NOW));
        assert_ne!(token, approval_token(&ids, NOW + 1));
    }

    #[test]
    fn invalid_episodes_are_typed_errors() {
        assert!(MemoryEntry::new(1, "ep", "", 1.0, 0.0, 1.0, NOW).is_err());
        assert!(MemoryEntry::new(1, "ep", "x", 1.0, -1.0, 1.0, NOW).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bundle() -> MemoryBundle {
        let mut bundle = MemoryBundle::new();
        let ids = match bundle.add_document(
            "guide.md",
            "docs",
            "# Guide\n\nHybrid retrieval combines BM25 and dense vectors.\n\n## Search\n\nMetadata filters narrow results.",
        ) {
            Ok(ids) => ids,
            Err(error) => panic!("{error}"),
        };
        assert!(!ids.is_empty());
        bundle
    }

    #[test]
    fn chunking_and_stats_work() {
        let bundle = bundle();
        let stats = bundle.stats();
        assert!(stats.chunks > 0);
        assert_eq!(stats.documents, 1);
        assert_eq!(stats.collections, 1);
        assert_eq!(stats.private, 0);
    }

    #[test]
    fn bm25_finds_relevant_chunks() {
        let bundle = bundle();
        let hits = match bundle.search_lexical("BM25 dense vectors", 5, None) {
            Ok(hits) => hits,
            Err(error) => panic!("{error}"),
        };
        assert!(!hits.is_empty());
        assert_eq!(hits[0].source, SearchSource::Lexical);
        assert!(hits[0].content.to_lowercase().contains("bm25"));
    }

    #[test]
    fn metadata_filter_restricts_results() {
        let mut bundle = MemoryBundle::new();
        let ids = match bundle.add_chunks("a.md", "docs", &["public chunk about finance"]) {
            Ok(ids) => ids,
            Err(error) => panic!("{error}"),
        };
        if let Some(chunk) = bundle.chunks.iter_mut().find(|c| c.id == ids[0]) {
            chunk.metadata = serde_json::json!({ "category": "finance" });
        }
        let _ = bundle.add_chunks("b.md", "docs", &["another chunk about sports"]);
        let filter = SearchFilter {
            metadata: Some(MetadataFilter::eq(
                "category",
                crate::filter::Scalar::String("finance".into()),
            )),
            ..SearchFilter::default()
        };
        let hits = match bundle.search_lexical("chunk", 10, Some(&filter)) {
            Ok(hits) => hits,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].document_path, "a.md");
    }

    #[test]
    fn vector_search_and_rrf_fusion_work() {
        let mut bundle = bundle();
        let ids: Vec<i64> = bundle.chunks.iter().map(|chunk| chunk.id).collect();
        for id in ids {
            if let Err(error) = bundle.set_embedding(id, &[1.0, 0.0, 0.0]) {
                panic!("{error}");
            }
        }
        let vector_hits =
            match bundle.search_vector(&[1.0, 0.0, 0.0], 5, None, DistanceMetric::Cosine) {
                Ok(hits) => hits,
                Err(error) => panic!("{error}"),
            };
        assert!(!vector_hits.is_empty());
        let hybrid = match bundle.search_hybrid("retrieval", Some(&[1.0, 0.0, 0.0]), 5, None) {
            Ok(hits) => hits,
            Err(error) => panic!("{error}"),
        };
        assert!(!hybrid.is_empty());
        assert!(hybrid.iter().all(|hit| hit.source == SearchSource::Hybrid));
    }

    #[test]
    fn byte_buffer_roundtrip_preserves_content() {
        let mut bundle = bundle();
        let ids = match bundle.add_chunks("extra.md", "docs", &["serialized chunk"]) {
            Ok(ids) => ids,
            Err(error) => panic!("{error}"),
        };
        if let Err(error) = bundle.set_embedding(ids[0], &[0.5, 0.5]) {
            panic!("{error}");
        }
        let bytes = match bundle.to_bytes() {
            Ok(bytes) => bytes,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(&bytes[..4], MEMORY_MAGIC);
        let restored = match MemoryBundle::from_bytes(&bytes) {
            Ok(restored) => restored,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(restored.stats().chunks, bundle.stats().chunks);
        let hits = match restored.search_lexical("serialized", 5, None) {
            Ok(hits) => hits,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(hits[0].document_path, "extra.md");
    }

    #[test]
    fn bad_magic_is_rejected() {
        assert!(MemoryBundle::from_bytes(b"NOPE{}").is_err());
    }

    #[test]
    fn private_chunks_are_hidden_from_search() {
        let mut bundle = MemoryBundle::new();
        let _ = bundle.add_chunks("secret.md", "docs", &["SECRET-1234 visible text"]);
        bundle.chunks[0].visibility = Visibility::Private;
        let hits = match bundle.search_lexical("SECRET", 10, None) {
            Ok(hits) => hits,
            Err(error) => panic!("{error}"),
        };
        assert!(hits.is_empty());
        assert_eq!(bundle.stats().private, 1);
    }

    #[test]
    fn invalid_inputs_are_typed_errors() {
        let mut bundle = MemoryBundle::new();
        assert!(bundle.add_document("", "docs", "text").is_err());
        assert!(bundle.add_chunks("a", "docs", &[]).is_err());
        assert!(bundle.set_embedding(999, &[1.0]).is_err());
        assert!(bundle.set_embedding(1, &[]).is_err());
    }

    #[test]
    fn natural_language_filter_is_applied() {
        let mut bundle = MemoryBundle::new();
        let ids = match bundle.add_chunks("finance.md", "docs", &["quarterly finance report"]) {
            Ok(ids) => ids,
            Err(error) => panic!("{error}"),
        };
        if let Some(chunk) = bundle.chunks.iter_mut().find(|c| c.id == ids[0]) {
            chunk.metadata = serde_json::json!({ "category": "finance" });
        }
        let hits = match bundle.search_with_natural_filter("report", "finance docs", 5) {
            Ok(hits) => hits,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(hits.len(), 1);
    }
}
