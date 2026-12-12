#![forbid(unsafe_code)]
//! # Kivara Embed
//!
//! 100% local, offline-first embedding & reranking providers for Kivara.
//!
//! Two backends share one surface:
//! - **`onnx` feature (default)**: [`FastEmbedProvider`] and
//!   [`FastEmbedReranker`] run quantized/full ONNX models (e.g.
//!   `BAAI/bge-small-en-v1.5`, `BGERerankerBase`) via the `fastembed` crate.
//!   Models load lazily on first use; dimension and model identity come from
//!   static model metadata, so they are available before any download. The
//!   ONNX Runtime library is loaded dynamically at runtime (`ORT_DYLIB_PATH`)
//!   and model files are fetched from the Hugging Face endpoint configured by
//!   `HF_ENDPOINT`.
//! - **`mock` feature (default)**: [`HashingEmbedder`] (deterministic
//!   feature-hashing, used for offline tests and as an automatic fallback) and
//!   [`MockReranker`] (keyword overlap) keep tests fast and deterministic.

use thiserror::Error;

/// Error type of embedding & reranking providers.
#[derive(Debug, Error)]
pub enum EmbedError {
    /// The provider was configured with invalid parameters.
    #[error("invalid embedder configuration: {0}")]
    InvalidConfig(String),
    /// The embedding backend failed at runtime.
    #[error("embedding backend failure: {0}")]
    Backend(String),
    /// The local ONNX model/runtime could not load: no network, no cached
    /// model or an incompatible `onnxruntime` library. The payload is the full
    /// actionable message for the user, so it is printed without a wrapper.
    #[error("{0}")]
    OfflineOnnx(String),
}

/// A batched, local text → vector provider.
///
/// Implementations must be thread-safe and deterministic: the same input and
/// configuration always produce the same vector, which is what makes stored
/// embeddings reproducible across runs.
pub trait EmbeddingProvider: Send + Sync {
    /// Identifier persisted next to vectors in the `.kiv` file.
    fn model_name(&self) -> &str;

    /// Dimensionality of the produced vectors.
    fn dim(&self) -> usize;

    /// Number of times this provider fell back to a secondary backend.
    /// Plain providers return `0`; [`AdaptiveFallbackEmbedder`] overrides it.
    fn fallback_count(&self) -> usize {
        0
    }

    /// Embeds a batch of inputs, returning exactly one vector per input,
    /// in order.
    ///
    /// # Errors
    /// Fails when the backend cannot process the batch.
    fn embed(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError>;
}

/// One reranked candidate: position in the input list plus relevance score.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredIndex {
    /// Index of the document in the input slice.
    pub index: usize,
    /// Relevance score; higher is more relevant.
    pub score: f32,
}

/// A query → document relevance scorer (cross-encoder style).
///
/// Implementations must be thread-safe. Scores need only be comparable
/// within a single [`Reranker::rerank`] call.
pub trait Reranker: Send + Sync {
    /// Identifier persisted in logs/CLI output.
    fn model_name(&self) -> &str;

    /// Re-scores `documents` against `query`, returning at most `top_k`
    /// `(index, score)` pairs sorted by descending score (ties broken by
    /// ascending index for determinism).
    ///
    /// # Errors
    /// Fails when the backend cannot process the batch.
    fn rerank(
        &self,
        query: &str,
        documents: &[&str],
        top_k: usize,
    ) -> Result<Vec<ScoredIndex>, EmbedError>;
}

// ---------------------------------------------------------------------------
// Mock backend (feature "mock")
// ---------------------------------------------------------------------------

/// Deterministic feature-hashing embedder (offline fallback / tests).
///
/// Tokens (lowercased alphanumeric runs of length ≥ 2) are hashed with BLAKE3;
/// each token increments or decrements a pseudo-random bucket ("hashing
/// trick") and the result is L2-normalized. No network, no models, no state.
#[cfg(feature = "mock")]
#[derive(Debug, Clone)]
pub struct HashingEmbedder {
    dim: usize,
}

#[cfg(feature = "mock")]
impl HashingEmbedder {
    /// Default dimensionality (`256`).
    pub const DEFAULT_DIM: usize = 256;

    /// Creates an embedder with an explicit dimension.
    ///
    /// # Errors
    /// Returns [`EmbedError::InvalidConfig`] when `dim == 0`.
    pub fn new(dim: usize) -> Result<Self, EmbedError> {
        if dim == 0 {
            return Err(EmbedError::InvalidConfig(
                "dim must be greater than zero".into(),
            ));
        }
        Ok(Self { dim })
    }

    fn embed_one(&self, text: &str) -> Vec<f32> {
        let mut out = vec![0.0f32; self.dim];
        for token in tokens(text) {
            let digest = blake3::hash(token.as_bytes());
            let bytes = digest.as_bytes();
            let bucket =
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize % self.dim;
            let sign = if bytes[4] & 1 == 0 { 1.0 } else { -1.0 };
            out[bucket] += sign;
        }
        l2_normalize(&mut out);
        out
    }
}

#[cfg(feature = "mock")]
impl EmbeddingProvider for HashingEmbedder {
    fn model_name(&self) -> &str {
        "kivara-hashing-v1"
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        Ok(inputs.iter().map(|input| self.embed_one(input)).collect())
    }
}

/// Keyword-overlap reranker used by offline tests and as a rerank fallback.
#[cfg(feature = "mock")]
#[derive(Debug, Clone, Copy, Default)]
pub struct MockReranker;

#[cfg(feature = "mock")]
impl Reranker for MockReranker {
    fn model_name(&self) -> &str {
        "mock-overlap-v1"
    }

    fn rerank(
        &self,
        query: &str,
        documents: &[&str],
        top_k: usize,
    ) -> Result<Vec<ScoredIndex>, EmbedError> {
        if documents.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }
        let terms: Vec<String> = query
            .split(|ch: char| !ch.is_alphanumeric())
            .filter(|term| term.chars().count() >= 2)
            .map(str::to_lowercase)
            .collect();
        let mut scored: Vec<ScoredIndex> = documents
            .iter()
            .enumerate()
            .map(|(index, document)| {
                let words: Vec<String> = document
                    .split(|ch: char| !ch.is_alphanumeric())
                    .map(str::to_lowercase)
                    .collect();
                let score = terms
                    .iter()
                    .filter(|term| words.iter().any(|word| word.contains(term.as_str())))
                    .count() as f32;
                ScoredIndex { index, score }
            })
            .collect();
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.index.cmp(&b.index))
        });
        scored.truncate(top_k);
        Ok(scored)
    }
}

/// Lowercased alphanumeric tokens of length ≥ 2.
#[cfg(feature = "mock")]
fn tokens(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|ch: char| !ch.is_alphanumeric())
        .filter(|token| token.chars().count() >= 2)
        .map(str::to_lowercase)
}

/// In-place L2 normalization; zero vectors are left as zero.
#[cfg(feature = "mock")]
fn l2_normalize(vector: &mut [f32]) {
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 && norm.is_finite() {
        for value in vector {
            *value /= norm;
        }
    }
}

// ---------------------------------------------------------------------------
// fastembed/ONNX backend (feature "onnx")
// ---------------------------------------------------------------------------

/// Lazy single-initialization cache shared by the ONNX providers.
///
/// The first call initializes the model; a failure is remembered (as a
/// message) and surfaced on every later call until the provider is dropped.
enum LazyState<T> {
    Unloaded,
    Loaded(Box<T>),
    Failed(Box<str>),
}

/// Runs `f` with the lazily initialized model, initializing it on first use.
fn with_lazy<T, R>(
    state: &parking_lot::Mutex<LazyState<T>>,
    init: impl FnOnce() -> Result<T, EmbedError>,
    f: impl FnOnce(&mut T) -> Result<R, EmbedError>,
) -> Result<R, EmbedError> {
    let mut guard = state.lock();
    if let LazyState::Failed(message) = &*guard {
        return Err(EmbedError::Backend(message.to_string()));
    }
    if matches!(&*guard, LazyState::Unloaded) {
        match init() {
            Ok(model) => *guard = LazyState::Loaded(Box::new(model)),
            Err(error) => {
                let message = format!("{error}");
                *guard = LazyState::Failed(message.clone().into_boxed_str());
                return Err(EmbedError::Backend(message));
            }
        }
    }
    match &mut *guard {
        LazyState::Loaded(model) => f(model),
        LazyState::Failed(message) => Err(EmbedError::Backend(message.to_string())),
        LazyState::Unloaded => Err(EmbedError::Backend(
            "lazy model state invariant violated".into(),
        )),
    }
}

#[cfg(feature = "onnx")]
pub use onnx_backend::{DEFAULT_RERANK_MODEL, FastEmbedProvider, FastEmbedReranker};

#[cfg(feature = "remote")]
pub use remote::OpenAICompatibleEmbedder;

pub mod adaptive;
pub use adaptive::{
    AdaptiveFallbackEmbedder, FallbackEvent, IngestCostEstimate, default_price_per_million,
    estimate_ingest_cost, estimate_tokens,
};
#[cfg(feature = "remote")]
pub use adaptive::{adaptive_from_provider, estimate_provider_ingest_cost};

pub mod multimodal;
#[cfg(feature = "remote")]
pub mod providers;
#[cfg(feature = "remote")]
pub use multimodal::remote_multimodal_embedder;
pub use multimodal::{
    DEFAULT_SHARED_DIM, HashingMultimodalEmbedder, Modality, MultimodalEmbedder, MultimodalInput,
    TextProviderMultimodalEmbedder, cross_modal_similarity,
};
#[cfg(feature = "remote")]
pub use providers::{
    DEFAULT_PROVIDER_BATCH_SIZE, HfMirror, MAX_MODEL_FILE_BYTES, ProviderConfig, ProviderKind,
    RestEmbedder, select_hf_endpoint,
};

#[cfg(feature = "remote")]
mod remote;

#[cfg(feature = "onnx")]
mod onnx_backend {
    use super::{EmbedError, EmbeddingProvider, LazyState, Reranker, ScoredIndex, with_lazy};
    use fastembed::{
        EmbeddingModel, InitOptionsUserDefined, Pooling, RerankInitOptions, RerankerModel,
        TextEmbedding, TextInitOptions, TextRerank, TokenizerFiles, UserDefinedEmbeddingModel,
    };
    use parking_lot::Mutex;
    use std::path::Path;

    /// Embedding batch size handed to ONNX Runtime.
    const EMBED_BATCH: usize = 32;
    /// Reranking batch size handed to ONNX Runtime.
    const RERANK_BATCH: usize = 32;

    /// Local ONNX embeddings via `fastembed` (`BAAI/bge-small-en-v1.5` by
    /// default). The model initializes lazily on the first [`EmbeddingProvider::embed`]
    /// call; `model_name`/`dim` come from static metadata and never trigger a
    /// download.
    pub struct FastEmbedProvider {
        model: EmbeddingModel,
        model_code: Box<str>,
        dimension: usize,
        state: Mutex<LazyState<TextEmbedding>>,
    }

    impl FastEmbedProvider {
        /// Default embedding model: `BAAI/bge-small-en-v1.5` (384 dims).
        pub const DEFAULT_MODEL: EmbeddingModel = EmbeddingModel::BGESmallENV15;

        /// Creates a provider for `model` without touching the network.
        ///
        /// # Errors
        /// Fails when the model is not present in fastembed's registry.
        pub fn new(model: EmbeddingModel) -> Result<Self, EmbedError> {
            let info = TextEmbedding::get_model_info(&model)
                .map_err(|error| EmbedError::Backend(format!("{error}")))?;
            let model_code = info.model_code.clone().into_boxed_str();
            let dimension = info.dim;
            Ok(Self {
                model,
                model_code,
                dimension,
                state: Mutex::new(LazyState::Unloaded),
            })
        }

        /// The fastembed model enum backing this provider.
        #[must_use]
        pub fn model(&self) -> EmbeddingModel {
            self.model.clone()
        }

        /// Creates a provider from model files on local disk, with no network use.
        ///
        /// Reads `{dir}/model.onnx` plus the tokenizer files
        /// (`tokenizer.json`, `tokenizer_config.json`, `config.json`,
        /// `special_tokens_map.json`) and initializes the ONNX session
        /// eagerly. BGE-style models use CLS pooling.
        ///
        /// # Errors
        /// Fails on unreadable files or ONNX session initialization errors.
        pub fn from_local_model(
            model_dir: &Path,
            model_code: &str,
            dim: usize,
        ) -> Result<Self, EmbedError> {
            let read = |name: &str| -> Result<Vec<u8>, EmbedError> {
                std::fs::read(model_dir.join(name))
                    .map_err(|error| EmbedError::Backend(format!("reading {name}: {error}")))
            };
            let onnx_file = read("model.onnx")?;
            let tokenizer_files = TokenizerFiles {
                tokenizer_file: read("tokenizer.json")?,
                config_file: read("config.json")?,
                special_tokens_map_file: read("special_tokens_map.json")?,
                tokenizer_config_file: read("tokenizer_config.json")?,
            };
            let user_model = UserDefinedEmbeddingModel::new(onnx_file, tokenizer_files)
                .with_pooling(Pooling::Cls);
            let embedding =
                TextEmbedding::try_new_from_user_defined(user_model, InitOptionsUserDefined::new())
                    .map_err(|error| EmbedError::Backend(format!("{error}")))?;
            Ok(Self {
                model: Self::DEFAULT_MODEL,
                model_code: Box::from(model_code),
                dimension: dim,
                state: Mutex::new(LazyState::Loaded(Box::new(embedding))),
            })
        }
    }

    impl EmbeddingProvider for FastEmbedProvider {
        fn model_name(&self) -> &str {
            &self.model_code
        }

        fn dim(&self) -> usize {
            self.dimension
        }

        fn embed(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
            if inputs.is_empty() {
                return Ok(Vec::new());
            }
            let model = self.model.clone();
            with_lazy(
                &self.state,
                || {
                    TextEmbedding::try_new(
                        TextInitOptions::new(model).with_show_download_progress(true),
                    )
                    .map_err(|error| EmbedError::Backend(format!("{error}")))
                },
                |embedding| {
                    embedding
                        .embed(inputs, Some(EMBED_BATCH))
                        .map_err(|error| EmbedError::Backend(format!("{error}")))
                },
            )
        }
    }

    /// Local cross-encoder reranking via `fastembed`
    /// (`BAAI/bge-reranker-base` by default). Lazy like
    /// [`FastEmbedProvider`].
    pub struct FastEmbedReranker {
        model: RerankerModel,
        model_code: Box<str>,
        state: Mutex<LazyState<TextRerank>>,
    }

    impl FastEmbedReranker {
        /// Default reranking model.
        pub const DEFAULT_MODEL: RerankerModel = RerankerModel::BGERerankerBase;

        /// Creates a reranker for `model` without touching the network.
        ///
        /// # Errors
        /// Fails when the model is not present in fastembed's registry.
        pub fn new(model: RerankerModel) -> Result<Self, EmbedError> {
            let info = TextRerank::get_model_info(&model);
            Ok(Self {
                model,
                model_code: info.model_code.clone().into_boxed_str(),
                state: Mutex::new(LazyState::Unloaded),
            })
        }
    }

    /// Default reranking model exported for callers that construct the
    /// reranker generically.
    pub const DEFAULT_RERANK_MODEL: RerankerModel = RerankerModel::BGERerankerBase;

    impl Reranker for FastEmbedReranker {
        fn model_name(&self) -> &str {
            &self.model_code
        }

        fn rerank(
            &self,
            query: &str,
            documents: &[&str],
            top_k: usize,
        ) -> Result<Vec<ScoredIndex>, EmbedError> {
            if documents.is_empty() || top_k == 0 {
                return Ok(Vec::new());
            }
            let model = self.model.clone();
            let results = with_lazy(
                &self.state,
                || {
                    TextRerank::try_new(
                        RerankInitOptions::new(model).with_show_download_progress(true),
                    )
                    .map_err(|error| EmbedError::Backend(format!("{error}")))
                },
                |reranker| {
                    reranker
                        .rerank(query, documents, false, Some(RERANK_BATCH))
                        .map_err(|error| EmbedError::Backend(format!("{error}")))
                },
            )?;
            let mut scored: Vec<ScoredIndex> = results
                .into_iter()
                .map(|result| ScoredIndex {
                    index: result.index,
                    score: result.score,
                })
                .collect();
            scored.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.index.cmp(&b.index))
            });
            scored.truncate(top_k);
            Ok(scored)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expect_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(err) => panic!("expected success, got: {err:?}"),
        }
    }

    #[cfg(feature = "mock")]
    mod mock {
        use super::*;

        #[test]
        fn deterministic_and_normalized() {
            let embedder = expect_ok(HashingEmbedder::new(HashingEmbedder::DEFAULT_DIM));
            let first = expect_ok(embedder.embed(&["the quick brown fox jumps over the lazy dog"]));
            let second =
                expect_ok(embedder.embed(&["the quick brown fox jumps over the lazy dog"]));
            assert_eq!(first, second);
            let vector = &first[0];
            assert_eq!(vector.len(), HashingEmbedder::DEFAULT_DIM);
            let norm: f32 = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "expected unit norm, got {norm}");
        }

        #[test]
        fn empty_input_yields_zero_vector() {
            let embedder = expect_ok(HashingEmbedder::new(64));
            let vectors = expect_ok(embedder.embed(&[""]));
            assert_eq!(vectors[0], vec![0.0; 64]);
            let vectors = expect_ok(embedder.embed(&["!! ?? --"]));
            assert_eq!(vectors[0], vec![0.0; 64]);
        }

        #[test]
        fn batch_preserves_count_and_order() {
            let embedder = expect_ok(HashingEmbedder::new(64));
            let single = expect_ok(embedder.embed(&["alpha beta"]));
            let batch = expect_ok(embedder.embed(&["one", "alpha beta", "three"]));
            assert_eq!(batch.len(), 3);
            assert_eq!(batch[1], single[0]);
        }

        #[test]
        fn different_texts_produce_different_vectors() {
            let embedder = expect_ok(HashingEmbedder::new(256));
            let vectors = expect_ok(
                embedder.embed(&["database indexing internals", "recipe for sourdough bread"]),
            );
            assert_ne!(vectors[0], vectors[1]);
        }

        #[test]
        fn similar_texts_share_terms_and_direction() {
            let embedder = expect_ok(HashingEmbedder::new(256));
            let vectors = expect_ok(embedder.embed(&[
                "rust error handling patterns",
                "error handling patterns in rust",
            ]));
            let dot: f32 = vectors[0].iter().zip(&vectors[1]).map(|(a, b)| a * b).sum();
            assert!(
                dot > 0.5,
                "texts sharing most tokens should be close, dot={dot}"
            );
        }

        #[test]
        fn zero_dim_is_rejected() {
            assert!(HashingEmbedder::new(0).is_err());
        }

        #[test]
        fn model_name_is_stable() {
            let embedder = expect_ok(HashingEmbedder::new(32));
            assert_eq!(embedder.model_name(), "kivara-hashing-v1");
            assert_eq!(embedder.dim(), 32);
        }

        #[test]
        fn send_and_sync() {
            fn assert_traits<T: Send + Sync>() {}
            assert_traits::<HashingEmbedder>();
            assert_traits::<MockReranker>();
            assert_traits::<Box<dyn EmbeddingProvider>>();
        }

        #[test]
        fn mock_reranker_prefers_keyword_matches() {
            let reranker = MockReranker;
            let documents = [
                "sourdough starter feeding schedule",
                "rust error handling patterns and retries",
                "error handling in async javascript code",
            ];
            let scored = expect_ok(reranker.rerank("rust error handling", &documents, 3));
            assert_eq!(scored.len(), 3);
            assert_eq!(
                scored[0].index, 1,
                "doc with most query terms ranks first: {scored:?}"
            );
            // Three query terms in doc 1 vs two ("error", "handling") in doc 2.
            assert!(scored[0].score > scored[1].score);
        }

        #[test]
        fn mock_reranker_truncates_and_handles_empty() {
            let reranker = MockReranker;
            let scored = expect_ok(reranker.rerank("anything", &["a", "b"], 1));
            assert_eq!(scored.len(), 1);
            assert!(expect_ok(reranker.rerank("x", &[], 3)).is_empty());
            assert!(expect_ok(reranker.rerank("x", &["a"], 0)).is_empty());
        }
    }

    #[cfg(feature = "onnx")]
    mod onnx {
        use super::*;
        use crate::FastEmbedProvider;

        #[test]
        fn metadata_is_available_without_loading_models() {
            let provider = expect_ok(FastEmbedProvider::new(FastEmbedProvider::DEFAULT_MODEL));
            assert_eq!(provider.model_name(), "Xenova/bge-small-en-v1.5");
            assert_eq!(provider.dim(), 384);
            assert!(
                FastEmbedProvider::embed(&provider, &[])
                    .expect("empty batch")
                    .is_empty()
            );
        }

        #[test]
        fn fastembed_roundtrip_when_model_available() {
            // This test exercises the full ONNX path. It downloads the model
            // on first use (HF_ENDPOINT is honored) and is skipped, not
            // failed, in sandboxes without model access.
            let provider = match FastEmbedProvider::new(FastEmbedProvider::DEFAULT_MODEL) {
                Ok(provider) => provider,
                Err(error) => {
                    eprintln!("skipping onnx roundtrip: {error}");
                    return;
                }
            };
            let vectors =
                match provider.embed(&["kivara hybrid retrieval", "sourdough bread recipe"]) {
                    Ok(vectors) => vectors,
                    Err(error) => {
                        eprintln!("skipping onnx roundtrip: {error}");
                        return;
                    }
                };
            assert_eq!(vectors.len(), 2);
            assert_eq!(vectors[0].len(), provider.dim());
            assert_ne!(vectors[0], vectors[1]);
            let norm: f32 = vectors[0]
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt();
            assert!(
                (norm - 1.0).abs() < 0.05,
                "bge embeddings are normalized, got {norm}"
            );
        }
    }
}
