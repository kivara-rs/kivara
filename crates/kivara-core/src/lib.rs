#![forbid(unsafe_code)]
//! # Kivara Core
//!
//! The engine core of **Kivara**, an ultra-fast, single-file embedded RAG engine.
//!
//! Everything a `.kiv` bundle (or a legacy `.kivra` file) contains lives in
//! [`storage::Storage`]: documents, structure-aware [`chunker::Chunk`]s, an
//! FTS5 full-text index, an HNSW vector index ([`vector_index`]) and a
//! lightweight knowledge graph ([`graph`]).
//! Retrieval primitives ([`search::rrf_fuse`], [`search::cosine_similarity`])
//! fuse lexical BM25, HNSW vector and graph-expanded rankings into a single
//! hybrid result list. The [`pipeline`] module bundles loading, chunking,
//! embedding and persistence into one call shared by the CLI, the Python
//! bindings and `kivara watch`.
//!
//! Layering:
//! - [`paths`] — `.kiv` / `.kivra` extension resolution and migration planning.
//! - [`loader`] — PDF/HTML/DOCX/code/text ingestion into plain text.
//! - [`chunker`] — pure text → [`chunker::Chunk`] segmentation, no I/O.
//! - [`graph`] — entity extraction for chunk-entity linking.
//! - [`vector_index`] — pure-Rust HNSW graph with binary (de)serialization.
//! - [`storage`] — transactional persistence + lexical/vector/hybrid search.
//! - [`pipeline`] — end-to-end ingestion shared by all front ends.
//! - [`search`] — retrieval math and result types shared by all of the above.
//! - [`error`] — the single typed error surface of the crate.

#[cfg(feature = "sqlite")]
pub mod bundle;
pub mod chunker;
pub mod citation;
#[cfg(feature = "docx")]
pub mod docx;
pub mod error;
pub mod eval;
#[cfg(feature = "sqlite")]
pub mod federation;
pub mod filter;
#[cfg(feature = "sqlite")]
pub mod governance;
pub mod graph;
pub mod healing;
pub mod html_export;
pub mod importer;
pub mod lang_sandbox;
pub mod loader;
pub mod media;
pub mod memory;
#[cfg(feature = "sqlite")]
pub mod mesh;
#[cfg(feature = "sqlite")]
pub mod multimodal_store;
pub mod nlfilter;
pub mod paths;
#[cfg(feature = "sqlite")]
pub mod pipeline;
pub mod privacy;
pub mod quantize;
#[cfg(feature = "sqlite")]
pub mod recipes;
pub mod sanitizer;
pub mod search;
pub mod security_vault;
pub mod snapshot;
#[cfg(feature = "sqlite")]
pub mod storage;
pub mod vector_cache;
pub mod vector_index;

#[cfg(feature = "sqlite")]
pub use bundle::{
    Annotation, ExportedChunk, MigrationOutcome, Observability, RollbackOutcome, diff_bundle_files,
    embedding_cache_key, migrate_bundle,
};
pub use chunker::{
    AutoChunker, Chunk, Chunker, ChunkerConfig, CodeChunker, DocKind, MarkdownChunker, TextChunker,
    normalize_chunk_text,
};
pub use citation::{
    ChunkLocation, LINE_END_KEY, LINE_START_KEY, PAGE_KEY, annotate_chunks, format_citation,
    locate_chunk,
};
pub use error::{ChunkerError, KivaraError, LoaderError, Result, StorageError};
pub use eval::{
    CaseResult, EvalCase, EvalError, EvalReport, LanguageMetrics, Regression, evaluate,
};
#[cfg(feature = "sqlite")]
pub use federation::{
    BundleIdentity, CrossLink, CrossLinks, FederatedHit, FederationError, LinkedBundle,
    LinkedBundles, apply_graph_boost,
};
pub use filter::{MetadataFilter, Scalar};
#[cfg(feature = "sqlite")]
pub use governance::{
    AgentAction, AgentPolicy, BundleManifest, BundlePolicy, Governance, GovernanceError, KeyPair,
    ManifestDocument, VerificationReport, detect_query_language,
};
pub use graph::{
    EntityAdjacency, EntityHit, EntityKind, GraphPath, MAX_HOPS, extract_entities, multi_hop_paths,
};
pub use healing::{HealPlan, chunk_fingerprint, plan_healing};
#[cfg(feature = "sqlite")]
pub use html_export::export_bundle_html;
pub use html_export::{
    ExportSummary, HtmlChunk, MAX_CENTROID_TOKENS, MAX_EXPORT_CHUNKS, render_html, sanitize_chunks,
};
pub use importer::{
    ImportError, ImportFormat, ImportOptions, ImportedRecord, MAX_IMPORT_BYTES, MAX_IMPORT_RECORDS,
    parse_csv, read_csv, read_jsonl,
};
#[cfg(feature = "sqlite")]
pub use importer::{ImportSummary, ingest, read_chroma, read_source};
pub use lang_sandbox::{
    DetectedLanguage, LangSandboxError, LanguageRouter, LanguageStats, MAX_TUNE_BYTES, ModelRecipe,
    SandboxCase, SandboxReport, Script, TUNE_FORMAT, TuningOutcome, TuningPackage, TuningSample,
    amharic_starter_pack, blend_score, build_fts_query, builtin_pack, detect_language,
    detect_script, export_tuning_pack, import_tuning_pack, inspect_match, language_stats,
    normalize_ethiopic, summarize_cases, tokenize, tune_weights,
};
pub use loader::{CodeLang, LoadedDocument, SourceFormat, collect_files, detect_format, load_file};
pub use media::{
    MediaAsset, MediaError, MediaFilter, MediaHit, MediaLimits, MediaMetadata, MediaSegment,
    MediaStream, MediaType, build_media_asset, compress_payload, decompress_payload,
    make_thumbnail, probe_media,
};
pub use memory::{
    ConsolidationOutcome, DEFAULT_DECAY_RATE, DEFAULT_TRUST_LEVEL, EpisodicMemory,
    MAX_EPISODE_CHARS, MAX_EPISODES, MEMORY_MAGIC, MemoryBundle, MemoryChunk, MemoryEntry,
    MemoryStats, PruneCandidate, PruneOutcome, PrunePolicy, PrunePreview, ScoredEpisode,
    approval_token, plan_prune,
};
#[cfg(feature = "sqlite")]
pub use mesh::{
    DEFAULT_MESH_PORT, MAX_MESH_BYTES, MESH_MAGIC, MeshError, MeshRequest, MeshResponse, discover,
    encode_announcement, fetch_bundle, parse_announcement, ping, serve_once, verify_bundle_bytes,
};
#[cfg(feature = "sqlite")]
pub use multimodal_store::{MediaDetail, MediaInput, MediaRecord, MediaStats, Phase8Stats};
pub use nlfilter::{NaturalFilter, NlFilterError, parse_natural_filter};
pub use paths::{
    BRAND, DEFAULT_BUNDLE, LEGACY_EXTENSION, MigrationPlan, PRIMARY_EXTENSION, alternate_extension,
    is_bundle, is_legacy_bundle, is_primary_bundle, plan_migration, resolve_existing,
    with_primary_extension,
};
#[cfg(feature = "sqlite")]
pub use pipeline::{
    BatchEmbedder, DEFAULT_BATCH_SIZE, FileOutcome, FileStatus, IngestSummary, embed_missing,
    expand_inputs, ingest_inputs,
};
pub use privacy::{
    PRIVATE_MARKER, PUBLIC_MARKER, Visibility, annotate_markers, set_metadata_visibility,
};
pub use quantize::{
    BINARY_HEADER_BYTES, DEFAULT_RECALL_K, QuantizationMode, RankingQuality, binary_similarity,
    decode_binary, dequantize_binary, encode_binary, hamming_distance, quantize_binary,
    ranking_quality,
};
#[cfg(feature = "sqlite")]
pub use recipes::{
    PowerMode, RECIPE_FORMAT, RecipeError, RecipeStore, RecipeWeights, RerankPolicy,
    RetrievalRecipe, SearchLane, SearchPlan,
};
pub use sanitizer::{
    ContextBlock, INJECTION_PATTERNS, SanitizationFinding, SanitizedContent, TrustLevel,
    classify_source, context_block, format_context, provenance_marker, sanitize,
};
pub use search::{
    DEFAULT_RRF_K, DistanceMetric, SearchFilter, SearchHit, SearchSource, cosine_similarity,
    mmr_rerank, rrf_fuse,
};
pub use security_vault::{
    KEY_LEN, MAX_SEALED_BYTES, MIN_PASSWORD_LEN, NONCE_LEN, SALT_LEN, SEAL_MAGIC, SEAL_VERSION,
    SealInfo, VaultError, VaultParams, inspect_sealed, is_sealed, password_from_env, seal,
    seal_bytes, seal_file, unseal, unseal_bytes, unseal_file,
};
pub use snapshot::{
    BundleDiff, SnapshotChunk, SnapshotDocument, SnapshotInfo, SnapshotPayload, diff_payloads,
};
#[cfg(feature = "sqlite")]
pub use storage::{
    ChunkInfo, ChunkSecurity, DEFAULT_HNSW_MEMORY_BYTES, DocumentInfo, Options, SanitizationReport,
    SecurityEvent, Stats, Storage, TopEntity, UpsertOutcome, content_hash, decode_f32, encode_f32,
};
pub use vector_cache::{PagedVectorCache, ScoredId, VectorPage, VectorRecord, streaming_top_k};
pub use vector_index::{HnswIndex, HnswParams};

/// Deterministic offline embedder used by core tests (mirrors the hashing
/// trick of `kivara-embed::HashingEmbedder` without a dependency).
#[cfg(all(test, feature = "sqlite"))]
pub(crate) mod embed_test_support {
    use crate::error::Result;
    use crate::pipeline::BatchEmbedder;

    /// 64-dimension hashing embedder with a stable model name.
    #[derive(Default)]
    pub(crate) struct TestEmbedder;

    impl BatchEmbedder for TestEmbedder {
        fn model_name(&self) -> &str {
            "test-hashing-v1"
        }

        fn embed_batch(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>> {
            Ok(inputs
                .iter()
                .map(|text| {
                    let mut vector = vec![0.0f32; 64];
                    for token in text
                        .split(|ch: char| !ch.is_alphanumeric())
                        .filter(|token| token.chars().count() >= 2)
                    {
                        let digest = blake3::hash(token.to_lowercase().as_bytes());
                        let bytes = digest.as_bytes();
                        let bucket = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
                            as usize
                            % 64;
                        vector[bucket] += if bytes[4] & 1 == 0 { 1.0 } else { -1.0 };
                    }
                    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
                    if norm > 0.0 {
                        for value in &mut vector {
                            *value /= norm;
                        }
                    }
                    vector
                })
                .collect())
        }
    }
}
