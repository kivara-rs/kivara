//! Strongly-typed error hierarchy for Kivara.
//!
//! Every fallible operation in `kivara-core` returns [`Result`] with [`KivaraError`];
//! neither the crate nor its tests use `unwrap`/`expect`.

use thiserror::Error;

/// Convenience result alias used across all Kivara crates.
pub type Result<T, E = KivaraError> = std::result::Result<T, E>;

/// Top-level error for `kivara-core`.
#[derive(Debug, Error)]
pub enum KivaraError {
    /// Storage (SQLite) related failure.
    #[error(transparent)]
    Storage(#[from] StorageError),
    /// Chunking related failure.
    #[error(transparent)]
    Chunker(#[from] ChunkerError),
    /// Document loading (PDF/HTML/code ingestion) failure.
    #[error(transparent)]
    Loader(#[from] LoaderError),
    /// Filesystem related failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// Failure reported by an external engine component (e.g. an embedding
    /// provider bridged through the shared pipeline `BatchEmbedder`).
    #[error("external engine failure: {0}")]
    External(String),
    /// Natural-language filter translation failure.
    #[error(transparent)]
    NlFilter(#[from] crate::nlfilter::NlFilterError),
    /// Bundle evaluation failure.
    #[error(transparent)]
    Eval(#[from] crate::eval::EvalError),
    /// Multimodal media probing/compression/filter failure.
    #[error(transparent)]
    Media(#[from] crate::media::MediaError),
    /// Low-resource language sandbox failure.
    #[error(transparent)]
    Language(#[from] crate::lang_sandbox::LangSandboxError),
    /// Sealed-bundle vault failure.
    #[error(transparent)]
    Vault(#[from] crate::security_vault::VaultError),
    /// Migration/import failure.
    #[error(transparent)]
    Import(#[from] crate::importer::ImportError),
    /// Federated multi-bundle failure (schema v8).
    #[cfg(feature = "sqlite")]
    #[error(transparent)]
    Federation(#[from] crate::federation::FederationError),
    /// Bundle governance/attestation failure (schema v8).
    #[cfg(feature = "sqlite")]
    #[error(transparent)]
    Governance(#[from] crate::governance::GovernanceError),
    /// Retrieval recipe versioning failure (schema v8).
    #[cfg(feature = "sqlite")]
    #[error(transparent)]
    Recipe(#[from] crate::recipes::RecipeError),
    /// P2P mesh transfer failure (schema v8).
    #[cfg(feature = "sqlite")]
    #[error(transparent)]
    Mesh(#[from] crate::mesh::MeshError),
}

#[cfg(feature = "sqlite")]
impl From<rusqlite::Error> for KivaraError {
    fn from(value: rusqlite::Error) -> Self {
        Self::Storage(StorageError::Sql(value))
    }
}

impl From<serde_json::Error> for KivaraError {
    fn from(value: serde_json::Error) -> Self {
        Self::Storage(StorageError::Json(value))
    }
}

/// Errors raised by the single-file storage engine.
#[derive(Debug, Error)]
pub enum StorageError {
    /// Underlying SQLite failure.
    #[cfg(feature = "sqlite")]
    #[error("sqlite failure: {0}")]
    Sql(#[from] rusqlite::Error),
    /// JSON (de)serialization failure (chunk metadata).
    #[error("json failure: {0}")]
    Json(#[from] serde_json::Error),
    /// The file was written by an incompatible schema version.
    #[error("unsupported schema version {found} (expected {expected})")]
    UnsupportedSchema {
        /// Version string found in the file.
        found: String,
        /// Highest version this build understands.
        expected: u32,
    },
    /// An empty or otherwise invalid path was supplied.
    #[error("invalid path: {0}")]
    InvalidPath(String),
    /// The referenced document does not exist.
    #[error("document not found: {0}")]
    DocumentNotFound(String),
    /// The referenced chunk does not exist.
    #[error("chunk not found: {0}")]
    ChunkNotFound(String),
    /// A chunk failed ingestion validation; the whole transaction is aborted.
    #[error("invalid chunk at index {index}: {reason}")]
    InvalidChunk {
        /// 0-based position of the offending chunk.
        index: usize,
        /// Why the chunk was rejected.
        reason: String,
    },
    /// Malformed embedding payload or parameters.
    #[error("invalid embedding: {0}")]
    InvalidEmbedding(String),
    /// Malformed search parameters.
    #[error("invalid query: {0}")]
    InvalidQuery(String),
    /// Malformed or unreadable persisted vector index blob.
    #[error("invalid vector index: {0}")]
    InvalidIndex(String),
    /// A named snapshot does not exist.
    #[error("snapshot not found: {0}")]
    SnapshotNotFound(String),
    /// A named snapshot already exists and cannot be overwritten silently.
    #[error("snapshot already exists: {0}")]
    SnapshotAlreadyExists(String),
    /// A bundle migration could not be completed.
    #[error("bundle migration failed: {0}")]
    Migration(String),
    /// Invalid state supplied to a bundle service (visibility, verdict, ...).
    #[error("invalid bundle state: {0}")]
    InvalidBundleState(String),
}

/// Errors raised by the chunker.
#[derive(Debug, Error)]
pub enum ChunkerError {
    /// The chunker configuration is inconsistent.
    #[error("invalid chunker config: {0}")]
    InvalidConfig(String),
}

/// Errors raised by document loaders.
#[derive(Debug, Error)]
pub enum LoaderError {
    /// The format needs a cargo feature that is not enabled in this build.
    #[error("feature `{feature}` is disabled in this build; cannot load {format} files")]
    FeatureDisabled {
        /// Cargo feature that must be enabled.
        feature: &'static str,
        /// Human-readable format name.
        format: &'static str,
    },
    /// The extractor failed on the input document.
    #[error("extraction failed: {0}")]
    Extraction(String),
    /// Input exceeds a configured ingestion resource bound.
    #[error("ingestion limit exceeded: {kind} (limit {limit})")]
    LimitExceeded {
        /// Which bound was crossed.
        kind: &'static str,
        /// The bound that was exceeded.
        limit: String,
    },
}
