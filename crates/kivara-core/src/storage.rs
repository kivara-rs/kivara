//! The single-file `.kiv` storage engine.
//!
//! A `.kiv` file is a SQLite database in WAL mode holding every artifact of
//! the retrieval index: documents (deduplicated by BLAKE3 content hash),
//! chunks (with hierarchy and JSON metadata), an external-content FTS5 index
//! (kept in sync by triggers, so BM25 search needs no data duplication), dense
//! vector embeddings stored as little-endian `f32` blobs, a persisted pure-Rust
//! HNSW graph ([`crate::vector_index`]) and a lightweight knowledge graph
//! (`entities` / `chunk_entities`).
//!
//! All mutations run inside a single transaction. A failure at any point,
//! including chunk validation, rolls the whole operation back. The engine is
//! thread-safe: `Storage` is `Send + Sync` and every call serializes on the
//! connection. The HNSW index is kept in memory per `Storage` handle, lazily
//! loaded from (or rebuilt from) the persisted blob, and refreshed whenever
//! the embedding count drifts.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use rusqlite::{Connection, OptionalExtension, params, params_from_iter};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tracing::debug;

use crate::chunker::{Chunk, DocKind};
use crate::error::{KivaraError, Result, StorageError};
use crate::graph;
use crate::healing::{HealPlan, chunk_fingerprint, plan_healing};
use crate::sanitizer::{self, TrustLevel};
use crate::search::{
    DEFAULT_RRF_K, DistanceMetric, SearchFilter, SearchHit, SearchSource, rrf_fuse,
};
use crate::vector_index::{HnswIndex, HnswParams};

/// Schema version written to and required from the `meta` table.
///
/// v8 is an **additive** migration on top of v7: it creates the cross-bundle
/// graph link and versioned retrieval recipe tables, and adds exact
/// page/line citation columns to `chunks`. v7 added prompt-injection
/// provenance; v6 added multimodal media, language tuning and episodic memory.
/// Every v1–v7 `.kiv`/`.kivra` file opens unchanged, with all row ids,
/// chunks, embeddings and HNSW blobs preserved.
pub const SCHEMA_VERSION: u32 = 8;

/// How long a connection waits for a competing writer before failing.
///
/// Every SQLite connection in the workspace uses this value so two separate
/// OS processes (`kivara serve` + `kivara mcp`) sharing one `.kiv` file wait
/// rather than failing with `SQLITE_BUSY`. 5 s comfortably exceeds a single
/// ingestion transaction while keeping a stuck peer from hanging forever.
pub const BUSY_TIMEOUT: Duration = Duration::from_secs(5);

/// Retry schedule used only while opening a file-backed bundle.
///
/// A freshly downloaded executable in a user profile folder can briefly hold
/// a Windows Defender scan lock on the `-wal`/`-shm` sidecars. SQLite reports
/// that as a transient disk I/O or busy/locked error. Six attempts with a
/// bounded 80–150 ms pause let the scan finish without surfacing a spurious
/// open failure; unrelated SQLite errors still fail immediately.
const OPEN_RETRY_ATTEMPTS: usize = 6;
const OPEN_RETRY_DELAYS_MS: [u64; OPEN_RETRY_ATTEMPTS - 1] = [80, 95, 110, 130, 150];

/// Number of candidate chunks whose entities seed graph expansion.
const GRAPH_SEED_LIMIT: usize = 8;

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY,
    path        TEXT NOT NULL,
    kind        TEXT NOT NULL,
    blake3_hash TEXT NOT NULL UNIQUE,
    byte_len    INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    created_at  INTEGER NOT NULL,
    updated_at  INTEGER NOT NULL,
    collection  TEXT NOT NULL DEFAULT 'default',
    UNIQUE (collection, path)
);

CREATE INDEX IF NOT EXISTS idx_documents_collection ON documents(collection);

CREATE TABLE IF NOT EXISTS chunks (
    id             INTEGER PRIMARY KEY,
    document_id    INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    seq            INTEGER NOT NULL,
    content        TEXT NOT NULL,
    char_len       INTEGER NOT NULL,
    token_estimate INTEGER NOT NULL,
    hierarchy_path TEXT NOT NULL DEFAULT '',
    heading_level  INTEGER,
    metadata       TEXT NOT NULL DEFAULT '{}',
    visibility     TEXT NOT NULL DEFAULT 'public',
    -- schema v7 (additive): prompt-injection hardening provenance
    trust_level    TEXT NOT NULL DEFAULT 'trusted_local',
    provenance     TEXT NOT NULL DEFAULT '',
    sanitized      INTEGER NOT NULL DEFAULT 0,
    UNIQUE (document_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);

CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id     INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    model        TEXT NOT NULL,
    dim          INTEGER NOT NULL,
    quantization TEXT NOT NULL DEFAULT 'f32',
    vector       BLOB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_embeddings_model ON embeddings(model);
CREATE INDEX IF NOT EXISTS idx_embeddings_quant ON embeddings(quantization);

CREATE TABLE IF NOT EXISTS entities (
    id          INTEGER PRIMARY KEY,
    key         TEXT NOT NULL UNIQUE,
    display     TEXT NOT NULL,
    kind        TEXT NOT NULL,
    occurrences INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS chunk_entities (
    chunk_id  INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    PRIMARY KEY (chunk_id, entity_id)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS idx_chunk_entities_entity ON chunk_entities(entity_id);

CREATE TABLE IF NOT EXISTS vector_index (
    collection  TEXT NOT NULL,
    model       TEXT NOT NULL,
    dim         INTEGER NOT NULL,
    built_at    INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    graph       BLOB NOT NULL,
    PRIMARY KEY (collection, model)
);

-- ---------------------------------------------------------------------------
-- Schema v5 (additive): collection metrics, named snapshots, self-evaluation,
-- human annotations, content-addressed embedding cache and local telemetry.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS collection_config (
    collection      TEXT PRIMARY KEY,
    distance_metric TEXT NOT NULL DEFAULT 'cosine'
);

CREATE TABLE IF NOT EXISTS snapshots (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    created_at  INTEGER NOT NULL,
    note        TEXT NOT NULL DEFAULT '',
    payload     BLOB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_snapshots_created ON snapshots(created_at);

CREATE TABLE IF NOT EXISTS eval_cases (
    id           INTEGER PRIMARY KEY,
    query        TEXT NOT NULL,
    expected_id  TEXT NOT NULL,
    language     TEXT NOT NULL DEFAULT 'en',
    note         TEXT NOT NULL DEFAULT '',
    created_at   INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS annotations (
    id             INTEGER PRIMARY KEY,
    query          TEXT NOT NULL,
    chunk_id       INTEGER,
    document_path  TEXT NOT NULL DEFAULT '',
    verdict        TEXT NOT NULL,
    note           TEXT NOT NULL DEFAULT '',
    created_at     INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_annotations_query ON annotations(query);

CREATE TABLE IF NOT EXISTS embedding_cache (
    cache_key   TEXT NOT NULL,
    model       TEXT NOT NULL,
    dim         INTEGER NOT NULL,
    vector      BLOB NOT NULL,
    created_at  INTEGER NOT NULL,
    PRIMARY KEY (cache_key, model)
);

CREATE TABLE IF NOT EXISTS query_events (
    id             INTEGER PRIMARY KEY,
    created_at     INTEGER NOT NULL,
    latency_ms     REAL NOT NULL,
    hit_count      INTEGER NOT NULL,
    fallback_count INTEGER NOT NULL,
    lane           TEXT NOT NULL DEFAULT 'hybrid'
);

-- ---------------------------------------------------------------------------
-- Schema v6 (additive): unified multimodal assets, low-resource language
-- tuning packages, agentic episodic memory and pruning audit records.
-- No existing table is altered, so v5 files migrate in place with zero
-- row rewrites.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS media_assets (
    id             INTEGER PRIMARY KEY,
    document_path  TEXT NOT NULL,
    collection     TEXT NOT NULL DEFAULT 'default',
    media_type     TEXT NOT NULL,
    mime           TEXT NOT NULL,
    byte_size      INTEGER NOT NULL,
    stored_bytes   INTEGER NOT NULL,
    compression    TEXT NOT NULL DEFAULT 'zlib',
    content_hash   TEXT NOT NULL,
    duration_ms    INTEGER,
    width          INTEGER,
    height         INTEGER,
    segments       INTEGER NOT NULL DEFAULT 0,
    caption        TEXT NOT NULL DEFAULT '',
    thumbnail      BLOB,
    payload        BLOB NOT NULL,
    model          TEXT NOT NULL DEFAULT '',
    dim            INTEGER NOT NULL DEFAULT 0,
    vector         BLOB,
    visibility     TEXT NOT NULL DEFAULT 'public',
    created_at     INTEGER NOT NULL,
    UNIQUE (collection, document_path)
);

CREATE INDEX IF NOT EXISTS idx_media_type ON media_assets(media_type);
CREATE INDEX IF NOT EXISTS idx_media_hash ON media_assets(content_hash);

CREATE TABLE IF NOT EXISTS language_tuning (
    language    TEXT PRIMARY KEY,
    script      TEXT NOT NULL,
    payload     TEXT NOT NULL,
    updated_at  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_entries (
    id             INTEGER PRIMARY KEY,
    episode_id     TEXT NOT NULL,
    content        TEXT NOT NULL,
    importance     REAL NOT NULL DEFAULT 0.5,
    decay_rate     REAL NOT NULL DEFAULT 0.01,
    trust_level    REAL NOT NULL DEFAULT 0.5,
    created_at     INTEGER NOT NULL,
    last_accessed  INTEGER NOT NULL,
    access_count   INTEGER NOT NULL DEFAULT 0,
    metadata       TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_memory_episode ON memory_entries(episode_id);

CREATE TABLE IF NOT EXISTS prune_operations (
    id          INTEGER PRIMARY KEY,
    created_at  INTEGER NOT NULL,
    dry_run     INTEGER NOT NULL,
    candidates  INTEGER NOT NULL,
    removed     INTEGER NOT NULL,
    detail      TEXT NOT NULL DEFAULT ''
);

-- ---------------------------------------------------------------------------
-- Schema v7 (additive): prompt-injection scan results and chunk provenance.
-- Existing rows keep their default trust level and are reclassified lazily
-- by `Storage::sanitize_bundle`.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS security_events (
    id            INTEGER PRIMARY KEY,
    created_at    INTEGER NOT NULL,
    chunk_id      INTEGER,
    document_path TEXT NOT NULL DEFAULT '',
    pattern       TEXT NOT NULL,
    action        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_security_chunk ON security_events(chunk_id);

-- ---------------------------------------------------------------------------
-- Schema v8 (additive): federated graph links, versioned retrieval recipes,
-- and exact provenance. Existing rows keep NULL/0 locations and are filled
-- lazily on re-ingestion.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS cross_links (
    id           INTEGER PRIMARY KEY,
    src_bundle   TEXT NOT NULL,
    src_chunk    INTEGER NOT NULL,
    dst_bundle   TEXT NOT NULL,
    dst_chunk    INTEGER NOT NULL,
    relation     TEXT NOT NULL DEFAULT 'related',
    note         TEXT NOT NULL DEFAULT '',
    created_at   INTEGER NOT NULL,
    UNIQUE (src_bundle, src_chunk, dst_bundle, dst_chunk, relation)
);

CREATE INDEX IF NOT EXISTS idx_cross_links_source ON cross_links(src_bundle, src_chunk);
CREATE INDEX IF NOT EXISTS idx_cross_links_target ON cross_links(dst_bundle, dst_chunk);

CREATE TABLE IF NOT EXISTS retrieval_recipes (
    id           INTEGER PRIMARY KEY,
    name         TEXT NOT NULL,
    version      INTEGER NOT NULL,
    payload      TEXT NOT NULL,
    active       INTEGER NOT NULL DEFAULT 0,
    created_at   INTEGER NOT NULL,
    note         TEXT NOT NULL DEFAULT '',
    UNIQUE (name, version)
);

CREATE INDEX IF NOT EXISTS idx_recipes_name ON retrieval_recipes(name, version);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content,
    hierarchy_path,
    content='chunks',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS chunks_fts_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content, hierarchy_path)
    VALUES (new.id, new.content, new.hierarchy_path);
END;

CREATE TRIGGER IF NOT EXISTS chunks_fts_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, hierarchy_path)
    VALUES ('delete', old.id, old.content, old.hierarchy_path);
END;

CREATE TRIGGER IF NOT EXISTS chunks_fts_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, hierarchy_path)
    VALUES ('delete', old.id, old.content, old.hierarchy_path);
    INSERT INTO chunks_fts(rowid, content, hierarchy_path)
    VALUES (new.id, new.content, new.hierarchy_path);
END;
"#;

/// v1/v2/v3 → v4 migration: rebuilds `documents` (adds `collection` and a
/// per-collection path uniqueness) and `vector_index` (new composite
/// `(collection, model)` primary key), preserving all row ids and content.
/// Executed with foreign keys disabled during the table swap.
const MIGRATE_V4_SQL: &str = r#"
PRAGMA foreign_keys=OFF;
BEGIN TRANSACTION;

CREATE TABLE documents_v4 (
    id          INTEGER PRIMARY KEY,
    path        TEXT NOT NULL,
    kind        TEXT NOT NULL,
    blake3_hash TEXT NOT NULL UNIQUE,
    byte_len    INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    created_at  INTEGER NOT NULL,
    updated_at  INTEGER NOT NULL,
    collection  TEXT NOT NULL DEFAULT 'default',
    UNIQUE (collection, path)
);

INSERT INTO documents_v4
SELECT id, path, kind, blake3_hash, byte_len, chunk_count, created_at, updated_at, 'default'
FROM documents;

DROP TABLE documents;
ALTER TABLE documents_v4 RENAME TO documents;

-- v1/v2 files predate the HNSW table; create its v3 shape empty so the
-- copy below is a no-op for them.
CREATE TABLE IF NOT EXISTS vector_index (
    model       TEXT PRIMARY KEY,
    dim         INTEGER NOT NULL,
    built_at    INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    graph       BLOB NOT NULL
);

CREATE TABLE vector_index_v4 (
    collection  TEXT NOT NULL,
    model       TEXT NOT NULL,
    dim         INTEGER NOT NULL,
    built_at    INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    graph       BLOB NOT NULL,
    PRIMARY KEY (collection, model)
);

INSERT INTO vector_index_v4
SELECT 'default', model, dim, built_at, chunk_count, graph FROM vector_index;

DROP TABLE vector_index;
ALTER TABLE vector_index_v4 RENAME TO vector_index;

CREATE INDEX IF NOT EXISTS idx_documents_collection ON documents(collection);

UPDATE meta SET value = '4' WHERE key = 'schema_version';

COMMIT;
PRAGMA foreign_keys=ON;
"#;

/// v4 → v5 is strictly additive: [`SCHEMA_SQL`] creates the new tables
/// idempotently, [`Storage::ensure_v5_columns`] adds the one new column, and
/// this statement advances the recorded schema version. No existing row is
/// rewritten, so row ids, embeddings and HNSW blobs stay byte-identical.
const MIGRATE_V5_SQL: &str = "UPDATE meta SET value = '5' WHERE key = 'schema_version';";

/// v5 → v6 is strictly additive: [`SCHEMA_SQL`] creates the new tables
/// idempotently and this statement advances the recorded schema version.
const MIGRATE_V6_SQL: &str = "UPDATE meta SET value = '6' WHERE key = 'schema_version';";

/// v6 → v7 is strictly additive: the security tables and chunk columns are
/// created by [`SCHEMA_SQL`] / [`Storage::ensure_v7_columns`] before this
/// statement advances the version. No existing row is rewritten.
const MIGRATE_V7_SQL: &str = "UPDATE meta SET value = '7' WHERE key = 'schema_version';";

/// v7 → v8 is strictly additive: federation/recipe tables are created by
/// [`SCHEMA_SQL`] and the citation columns by [`Storage::ensure_v8_columns`]
/// before this statement advances the version. No row is rewritten.
const MIGRATE_V8_SQL: &str = "UPDATE meta SET value = '8' WHERE key = 'schema_version';";

/// Default in-memory HNSW budget (128 MiB) used when no explicit budget is
/// supplied through [`Options::max_hnsw_memory_bytes`].
pub const DEFAULT_HNSW_MEMORY_BYTES: usize = 128 * 1024 * 1024;

/// Full-text (BM25) candidate query shared by the lexical lane.
const LEXICAL_SQL: &str = "SELECT c.id, c.document_id, d.path, d.collection, c.seq, c.content, c.hierarchy_path, c.metadata, -bm25(chunks_fts) \
     FROM chunks_fts \
     JOIN chunks c ON c.id = chunks_fts.rowid \
     JOIN documents d ON d.id = c.document_id \
     WHERE chunks_fts MATCH ?1 \
     ORDER BY 9 DESC \
     LIMIT ?2";

/// Summary information about a stored document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentInfo {
    /// Row id.
    pub id: i64,
    /// Caller-supplied path key.
    pub path: String,
    /// [`DocKind`] string of the document.
    pub kind: String,
    /// BLAKE3 hex hash of the original content.
    pub blake3_hash: String,
    /// Original content length in bytes.
    pub byte_len: i64,
    /// Number of chunks derived from the content.
    pub chunk_count: i64,
}

/// Result of [`Storage::add_document`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpsertOutcome {
    /// The document as stored after the call.
    pub document: DocumentInfo,
    /// True when identical content was already indexed (no-op).
    pub deduplicated: bool,
    /// True when an existing document with the same path was re-indexed.
    pub reindexed: bool,
}

/// Metadata of a persisted HNSW index blob.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorIndexInfo {
    /// Embedding dimension the graph was built for.
    pub dim: i64,
    /// Number of nodes in the graph.
    pub chunk_count: i64,
    /// Unix timestamp of the last persistence.
    pub built_at: i64,
}

/// Aggregate index statistics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stats {
    /// Number of documents.
    pub documents: i64,
    /// Number of chunks.
    pub chunks: i64,
    /// Number of stored embedding vectors.
    pub embeddings: i64,
    /// Number of distinct entities in the knowledge graph.
    pub entities: i64,
    /// Sum of chunk char lengths.
    pub total_chars: i64,
    /// Size of the `.kiv` file on disk (`None` for in-memory stores).
    pub file_bytes: Option<u64>,
    /// Schema version of the store.
    pub schema_version: u32,
}

/// One high-frequency knowledge-graph entity (Studio UI view).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopEntity {
    /// Surface form of the entity.
    pub display: String,
    /// Entity kind string (`phrase`, `symbol`, `link`, `tag`).
    pub kind: String,
    /// How many chunk links reference this entity.
    pub occurrences: i64,
}

/// One node of the bounded Studio knowledge graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityGraphNode {
    /// Deduplicated entity key used by multi-hop traversal.
    pub key: String,
    /// Surface form shown in the UI.
    pub display: String,
    /// Entity kind string (`phrase`, `symbol`, `link`, `tag`).
    pub kind: String,
    /// Number of chunk links referencing this entity.
    pub occurrences: i64,
}

/// One co-occurrence edge: both entities appear in the same chunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityGraphEdge {
    /// Source entity key.
    pub source: String,
    /// Target entity key.
    pub target: String,
    /// Number of chunks in which both entities occur.
    pub weight: i64,
}

/// Bounded entity co-occurrence graph for the Studio SVG view.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityGraph {
    /// Highest-frequency entities, capped by the requested limit.
    pub nodes: Vec<EntityGraphNode>,
    /// Co-occurrence edges whose endpoints are both present in `nodes`.
    pub edges: Vec<EntityGraphEdge>,
}

/// Inspector view of one stored chunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkInfo {
    /// Chunk row id.
    pub id: i64,
    /// Position within its document.
    pub seq: i64,
    /// Chunk text.
    pub content: String,
    /// Joined heading hierarchy path.
    pub hierarchy_path: String,
    /// Number of Unicode characters.
    pub char_len: i64,
}

/// In-memory HNSW slot of one handle, invalidated on embedding writes.
enum IndexSlot {
    Empty,
    Ready {
        model: String,
        collection: Option<String>,
        index: Arc<HnswIndex>,
    },
}

/// Store-level options applied on open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Options {
    /// Store newly written embeddings as affine `int8` blobs (~75% smaller
    /// than `f32`); existing rows keep their original encoding and searches
    /// transparently decode both.
    pub quantize_int8: bool,
    /// Hard in-memory budget for the HNSW graph. When the estimated graph
    /// footprint exceeds it, vector search switches to the bounded-RAM paged
    /// exact scan. `None` uses [`DEFAULT_HNSW_MEMORY_BYTES`].
    pub max_hnsw_memory_bytes: Option<usize>,
}

/// One problem found by [`Storage::diagnose`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoctorIssue {
    /// Subsystem: `integrity`, `foreign_keys`, `fts5`, `kvhx`, `graph`.
    pub component: String,
    /// Human-readable description of the problem.
    pub detail: String,
    /// Whether [`Storage::repair`] fixes it.
    pub repairable: bool,
}

/// Full health report of a `.kiv` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoctorReport {
    /// `true` when [`DoctorReport::issues`] is empty.
    pub healthy: bool,
    /// Every problem found, repairable or not.
    pub issues: Vec<DoctorIssue>,
    /// Logical collections present.
    pub collections: Vec<String>,
    /// Document count.
    pub documents: i64,
    /// Chunk count.
    pub chunks: i64,
    /// Embedding count.
    pub embeddings: i64,
    /// Entity count.
    pub entities: i64,
}

/// Trust/provenance classification stored for one chunk (schema v7).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkSecurity {
    /// Chunk id.
    pub chunk_id: i64,
    /// Trust classification assigned at ingestion time.
    pub trust_level: crate::sanitizer::TrustLevel,
    /// Human-readable provenance label (`local:docs/a.md`, `web:host`, ...).
    pub provenance: String,
    /// `true` once [`Storage::sanitize_bundle`] has processed the chunk.
    pub sanitized: bool,
}

/// One persisted security finding (schema v7).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecurityEvent {
    /// Monotonic event id.
    pub id: i64,
    /// Unix timestamp in seconds.
    pub created_at: i64,
    /// Affected chunk, when known.
    pub chunk_id: Option<i64>,
    /// Document path at scan time.
    pub document_path: String,
    /// Detected pattern name.
    pub pattern: String,
    /// `flagged` for directive patterns, `removed` for control characters.
    pub action: String,
}

/// Aggregate result of [`Storage::sanitize_bundle`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SanitizationReport {
    /// Number of chunks inspected.
    pub scanned: usize,
    /// Number of chunks whose trust level or text changed.
    pub sanitized: usize,
    /// Number of chunks with directive-pattern findings.
    pub flagged: usize,
    /// Total findings written to the audit table.
    pub findings: usize,
}

/// Thread-safe handle to one `.kiv` file (or in-memory store).
pub struct Storage {
    conn: Mutex<Connection>,
    path: Option<PathBuf>,
    index_slot: Mutex<IndexSlot>,
    quantize_int8: bool,
    max_hnsw_memory_bytes: usize,
    page_cache: Mutex<crate::vector_cache::PagedVectorCache>,
}

impl fmt::Debug for Storage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Storage")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl Storage {
    /// Opens (creating if absent) a `.kiv` bundle.
    ///
    /// Legacy `.kivra` files are resolved transparently: when the requested
    /// `.kiv` path does not exist but its `.kivra` sibling does, the legacy
    /// file is opened and migrated in place. Passing a `.kivra` path always
    /// opens that file as-is.
    ///
    /// # Errors
    /// Fails on I/O or SQLite errors, or on an unsupported schema version.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_options(path, Options::default())
    }

    /// Opens (creating if absent) a `.kiv` bundle with store-level options.
    ///
    /// # Errors
    /// Fails on I/O or SQLite errors, or on an unsupported schema version.
    pub fn open_with_options(path: impl AsRef<Path>, options: Options) -> Result<Self> {
        let requested = path.as_ref();
        if requested.as_os_str().is_empty() {
            return Err(
                StorageError::InvalidPath("kivara bundle path must not be empty".into()).into(),
            );
        }
        let resolved = crate::paths::resolve_existing(requested);
        let conn = open_with_retry(&resolved)?;
        let storage = Self {
            conn: Mutex::new(conn),
            path: Some(resolved.clone()),
            index_slot: Mutex::new(IndexSlot::Empty),
            quantize_int8: options.quantize_int8,
            max_hnsw_memory_bytes: options
                .max_hnsw_memory_bytes
                .unwrap_or(DEFAULT_HNSW_MEMORY_BYTES),
            page_cache: Mutex::new(crate::vector_cache::PagedVectorCache::new(
                options
                    .max_hnsw_memory_bytes
                    .unwrap_or(DEFAULT_HNSW_MEMORY_BYTES),
            )),
        };
        storage.init_schema(options)?;
        debug!(path = %resolved.display(), legacy = crate::paths::is_legacy_bundle(&resolved), "opened kivara bundle");
        Ok(storage)
    }

    /// Opens a transient in-memory store (tests and evaluation).
    ///
    /// # Errors
    /// Fails on SQLite errors, or on an unsupported schema version.
    pub fn open_in_memory() -> Result<Self> {
        Self::open_in_memory_with_options(Options::default())
    }

    /// Opens a transient in-memory store with store-level options.
    ///
    /// # Errors
    /// Fails on SQLite errors, or on an unsupported schema version.
    pub fn open_in_memory_with_options(options: Options) -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        configure(&conn)?;
        let storage = Self {
            conn: Mutex::new(conn),
            path: None,
            index_slot: Mutex::new(IndexSlot::Empty),
            quantize_int8: options.quantize_int8,
            max_hnsw_memory_bytes: options
                .max_hnsw_memory_bytes
                .unwrap_or(DEFAULT_HNSW_MEMORY_BYTES),
            page_cache: Mutex::new(crate::vector_cache::PagedVectorCache::new(
                options
                    .max_hnsw_memory_bytes
                    .unwrap_or(DEFAULT_HNSW_MEMORY_BYTES),
            )),
        };
        storage.init_schema(options)?;
        Ok(storage)
    }

    /// Bytes currently held by the bounded vector page cache.
    #[must_use]
    pub fn page_cache_bytes(&self) -> usize {
        self.page_cache.lock().bytes()
    }

    /// Path of the backing file, if this store is file-backed.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Shared connection handle for sibling modules implementing bundle
    /// services (snapshots, evaluation, embedding cache, ...).
    pub(crate) fn conn(&self) -> &Mutex<Connection> {
        &self.conn
    }

    /// Checkpoints the write-ahead log so a sealed copy of the file contains
    /// every committed change and no `-wal` sidecar is required.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn checkpoint(&self) -> Result<()> {
        let conn = self.conn.lock();
        conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
        Ok(())
    }

    /// Drops the cached in-memory HNSW graph after a bulk mutation.
    pub(crate) fn invalidate_index(&self) {
        *self.index_slot.lock() = IndexSlot::Empty;
    }

    fn init_schema(&self, options: Options) -> Result<()> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);",
        )?;
        let version: Option<String> = tx
            .query_row(
                "SELECT value FROM meta WHERE key = 'schema_version'",
                [],
                |row| row.get(0),
            )
            .optional()?;
        match version {
            Some(version) if version == SCHEMA_VERSION.to_string() => {
                // Already current. Still run the idempotent DDL as a safety
                // net for files that predate a later additive table.
                tx.execute_batch(SCHEMA_SQL)?;
                Self::ensure_v5_columns(&tx)?;
                Self::ensure_v7_columns(&tx)?;
                Self::ensure_v8_columns(&tx)?;
            }
            // v1/v2/v3 → v4 rebuilds `documents`/`vector_index`, then the
            // additive v5/v6/v7 steps create the new tables and columns.
            Some(version) if version == "1" || version == "2" || version == "3" => {
                tx.commit()?;
                conn.execute_batch(MIGRATE_V4_SQL)?;
                Self::migrate_to_v5(&conn)?;
                debug!(from = %version, to = SCHEMA_VERSION, "migrated kivara schema");
                return Ok(());
            }
            // v4 → v5 → v6 are chained additive steps: no existing row is
            // touched at any point in the chain.
            Some(version) if version == "4" => {
                tx.commit()?;
                Self::migrate_to_v5(&conn)?;
                debug!(from = 4, to = SCHEMA_VERSION, "migrated kivara schema");
                return Ok(());
            }
            // v5 → v6 → v7 are chained additive steps.
            Some(version) if version == "5" => {
                tx.commit()?;
                Self::migrate_to_v6(&conn)?;
                debug!(from = 5, to = SCHEMA_VERSION, "migrated kivara schema");
                return Ok(());
            }
            // v6 → v7 → v8 are additive steps (security, then governance).
            Some(version) if version == "6" => {
                tx.commit()?;
                Self::migrate_to_v7(&conn)?;
                debug!(from = 6, to = SCHEMA_VERSION, "migrated kivara schema");
                return Ok(());
            }
            // v7 → v8 adds federation, recipes and exact citation columns.
            Some(version) if version == "7" => {
                tx.commit()?;
                Self::migrate_to_v8(&conn)?;
                debug!(from = 7, to = SCHEMA_VERSION, "migrated kivara schema");
                return Ok(());
            }
            Some(version) => {
                return Err(StorageError::UnsupportedSchema {
                    found: version,
                    expected: SCHEMA_VERSION,
                }
                .into());
            }
            None => {
                tx.execute_batch(SCHEMA_SQL)?;
                Self::ensure_v8_columns(&tx)?;
                tx.execute(
                    "INSERT INTO meta (key, value) VALUES ('schema_version', ?1)",
                    params![SCHEMA_VERSION.to_string()],
                )?;
            }
        }
        if options.quantize_int8 {
            tx.execute(
                "INSERT INTO meta (key, value) VALUES ('quantization', 'int8') \
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Idempotent v4 → v5 migration. Runs [`SCHEMA_SQL`] (all `IF NOT
    /// EXISTS`), adds the one new column programmatically, then records v5.
    fn migrate_to_v5(conn: &Connection) -> Result<()> {
        conn.execute_batch(SCHEMA_SQL)?;
        Self::ensure_v5_columns(conn)?;
        conn.execute_batch(MIGRATE_V5_SQL)?;
        // Continue the additive chain so a v1–v4 file lands on the current
        // schema version in a single open() call.
        Self::migrate_to_v6(conn)
    }

    /// Idempotent v5 → v6 migration. Runs [`SCHEMA_SQL`] (all `IF NOT
    /// EXISTS`) and records v6. No existing row is rewritten.
    fn migrate_to_v6(conn: &Connection) -> Result<()> {
        conn.execute_batch(SCHEMA_SQL)?;
        conn.execute_batch(MIGRATE_V6_SQL)?;
        Self::migrate_to_v7(conn)
    }

    /// Idempotent v6 → v7 migration. Creates the security tables, adds the
    /// trust/provenance columns and records v7. No existing row is rewritten.
    fn migrate_to_v7(conn: &Connection) -> Result<()> {
        conn.execute_batch(SCHEMA_SQL)?;
        Self::ensure_v7_columns(conn)?;
        conn.execute_batch(MIGRATE_V7_SQL)?;
        Self::migrate_to_v8(conn)
    }

    /// Idempotent v7 → v8 migration. Creates the federation/recipe tables and
    /// adds citation columns without rewriting any existing row.
    fn migrate_to_v8(conn: &Connection) -> Result<()> {
        conn.execute_batch(SCHEMA_SQL)?;
        Self::ensure_v8_columns(conn)?;
        conn.execute_batch(MIGRATE_V8_SQL)?;
        Ok(())
    }

    /// Adds the exact-location columns when an older bundle lacks them.
    fn ensure_v8_columns(conn: &Connection) -> Result<()> {
        let mut stmt = conn.prepare("PRAGMA table_info(chunks)")?;
        let columns: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        drop(stmt);
        if !columns.iter().any(|column| column == "page_number") {
            conn.execute_batch(
                "ALTER TABLE chunks ADD COLUMN page_number INTEGER;
                 ALTER TABLE chunks ADD COLUMN line_start INTEGER;
                 ALTER TABLE chunks ADD COLUMN line_end INTEGER;",
            )?;
        }
        Ok(())
    }

    /// Adds the v7 trust columns when an older file lacks them.
    fn ensure_v7_columns(conn: &Connection) -> Result<()> {
        let mut stmt = conn.prepare("PRAGMA table_info(chunks)")?;
        let columns: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        drop(stmt);
        if !columns.iter().any(|column| column == "trust_level") {
            conn.execute_batch(
                "ALTER TABLE chunks ADD COLUMN trust_level TEXT NOT NULL DEFAULT 'trusted_local';",
            )?;
        }
        if !columns.iter().any(|column| column == "provenance") {
            conn.execute_batch(
                "ALTER TABLE chunks ADD COLUMN provenance TEXT NOT NULL DEFAULT '';",
            )?;
        }
        if !columns.iter().any(|column| column == "sanitized") {
            conn.execute_batch(
                "ALTER TABLE chunks ADD COLUMN sanitized INTEGER NOT NULL DEFAULT 0;",
            )?;
        }
        Ok(())
    }

    /// Adds `chunks.visibility` when a pre-v5 file lacks it. SQLite has no
    /// `ADD COLUMN IF NOT EXISTS`, so the column list is inspected first.
    fn ensure_v5_columns(conn: &Connection) -> Result<()> {
        let mut stmt = conn.prepare("PRAGMA table_info(chunks)")?;
        let columns: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        drop(stmt);
        if !columns.iter().any(|column| column == "visibility") {
            conn.execute_batch(
                "ALTER TABLE chunks ADD COLUMN visibility TEXT NOT NULL DEFAULT 'public';",
            )?;
        }
        Ok(())
    }

    /// Ingests a document atomically: chunks, FTS entries and knowledge-graph
    /// edges all commit together or not at all.
    ///
    /// - identical content anywhere in the store ⇒ `deduplicated` no-op;
    /// - same `path` with changed content ⇒ full re-index (`reindexed`);
    /// - new path ⇒ fresh insert.
    ///
    /// Any invalid chunk aborts the whole call and leaves the store untouched.
    ///
    /// # Errors
    /// Fails on SQLite/JSON errors, an empty path, or an invalid chunk.
    pub fn add_document(
        &self,
        path: &str,
        kind: DocKind,
        text: &str,
        chunks: &[Chunk],
    ) -> Result<UpsertOutcome> {
        self.add_document_in_collection(path, "default", kind, text, chunks)
    }

    /// Ingests a document into a named logical collection (schema v4+).
    ///
    /// Paths are unique per collection; BLAKE3 content hashes still
    /// deduplicate globally. When an existing path is re-indexed with partial
    /// edits, [`crate::healing`] reuses embeddings for unchanged chunks and
    /// only re-embeds changed chunks plus their immediate boundary neighbors.
    ///
    /// # Errors
    /// Fails on SQLite/JSON errors, an empty path/collection, or an invalid chunk.
    pub fn add_document_in_collection(
        &self,
        path: &str,
        collection: &str,
        kind: DocKind,
        text: &str,
        chunks: &[Chunk],
    ) -> Result<UpsertOutcome> {
        if path.trim().is_empty() {
            return Err(StorageError::InvalidPath("document path must not be empty".into()).into());
        }
        if collection.trim().is_empty() {
            return Err(
                StorageError::InvalidPath("collection name must not be empty".into()).into(),
            );
        }
        // Schema v8: derive exact page/line provenance once at ingestion from
        // the original text so every caller (CLI, SDK, pipeline) gets it.
        let mut located_chunks = chunks.to_vec();
        crate::citation::annotate_chunks(text, &mut located_chunks);
        let chunks = located_chunks.as_slice();
        let hash = content_hash(text);
        let outcome = {
            let mut conn = self.conn.lock();
            let tx = conn.transaction()?;
            let healing = capture_prior_state(&tx, path, collection, chunks)?;
            let request = IngestRequest {
                path,
                collection,
                kind,
                text,
                hash: &hash,
                chunks,
                healing: healing.as_ref(),
            };
            let result = ingest_document(&tx, request);
            match result {
                Ok(outcome) => {
                    tx.commit()?;
                    Ok(outcome)
                }
                Err(err) => {
                    // Explicit drop: rolling back before returning the error.
                    drop(tx);
                    Err(err)
                }
            }
        };
        match outcome {
            Ok(outcome) => {
                // Any write invalidates the in-memory HNSW graph: even when
                // healing restores the same embedding count, chunk ids change.
                if !outcome.deduplicated {
                    *self.index_slot.lock() = IndexSlot::Empty;
                }
                debug!(
                    path,
                    deduplicated = outcome.deduplicated,
                    reindexed = outcome.reindexed,
                    chunks = outcome.document.chunk_count,
                    "document ingested"
                );
                Ok(outcome)
            }
            Err(err) => Err(err),
        }
    }

    /// Full-text (BM25) search over the FTS5 index.
    ///
    /// The query is sanitized into quoted OR-joined terms, so user input never
    /// reaches FTS5 syntax. Score is `-bm25` (higher is better).
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn search_lexical(
        &self,
        query: &str,
        limit: usize,
        filter: Option<&SearchFilter>,
    ) -> Result<Vec<SearchHit>> {
        let fts_query = sanitize_fts_query(query);
        if fts_query.is_empty() {
            return Ok(Vec::new());
        }
        // Fetch a candidate pool and apply document/collection/metadata
        // filtering in Rust (no SQL string building, uniform across lanes).
        let limit = limit.clamp(1, 10_000);
        let candidates = limit.saturating_mul(4).max(32) as i64;
        let conn = self.conn.lock();
        let mut hits = Vec::new();
        let mut stmt = conn.prepare(LEXICAL_SQL)?;
        let rows = stmt.query_map(params![fts_query, candidates], map_lexical_row)?;
        for row in rows {
            hits.push(row?);
        }
        post_filter(&mut hits, filter);
        hits.truncate(limit);
        Ok(hits)
    }

    /// Language-aware lexical search (schema v6).
    ///
    /// Uses [`crate::lang_sandbox::build_fts_query`] to normalize Ethiopic
    /// punctuation, drop language stopwords and expand synonyms before the
    /// FTS5 MATCH. This is the retrieval half of the low-resource language
    /// sandbox; scores remain plain `-bm25`, and lane weighting is applied by
    /// [`crate::bundle`]'s weighted hybrid search.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn search_lexical_lang(
        &self,
        query: &str,
        limit: usize,
        package: Option<&crate::lang_sandbox::TuningPackage>,
    ) -> Result<Vec<SearchHit>> {
        let fts_query = crate::lang_sandbox::build_fts_query(query, package);
        if fts_query.is_empty() {
            return Ok(Vec::new());
        }
        let limit = limit.clamp(1, 10_000);
        let candidates = limit.saturating_mul(4).max(32) as i64;
        let conn = self.conn.lock();
        let mut hits = Vec::new();
        let mut stmt = conn.prepare(LEXICAL_SQL)?;
        let rows = stmt.query_map(params![fts_query, candidates], map_lexical_row)?;
        for row in rows {
            hits.push(row?);
        }
        hits.truncate(limit);
        Ok(hits)
    }

    /// Vector search. With a model filter this uses the persisted (or lazily
    /// rebuilt) HNSW graph with exact re-scoring of its candidates; without
    /// one it falls back to a brute-force cosine scan over all models.
    ///
    /// # Errors
    /// Fails on SQLite errors or a non-finite/empty query vector.
    pub fn search_vector(
        &self,
        vector: &[f32],
        limit: usize,
        filter: Option<&SearchFilter>,
    ) -> Result<Vec<SearchHit>> {
        if vector.is_empty() || vector.iter().any(|value| !value.is_finite()) {
            return Err(StorageError::InvalidEmbedding(
                "query vector must be non-empty and finite".into(),
            )
            .into());
        }
        let limit = limit.clamp(1, 10_000);
        let metric = self.metric_for_filter(filter)?;
        // A hot HNSW graph stays in memory for normal workloads. Once the
        // estimated graph footprint crosses the configured budget, switch to
        // a paged exact scan whose peak RAM is bounded by that budget.
        if self.estimated_vector_bytes(vector.len(), filter)? > self.max_hnsw_memory_bytes {
            return self.search_vector_paged(vector, limit, filter, metric);
        }
        match filter.and_then(|f| f.embedding_model.clone()) {
            Some(model) => self.search_vector_indexed(vector, limit, &model, filter, metric),
            None => self.search_vector_scan(vector, limit, filter, metric),
        }
    }

    /// Rough in-memory footprint of the vectors (plus graph links) a search
    /// would need. Uses a 2x factor to account for HNSW neighbor lists.
    fn estimated_vector_bytes(&self, dim: usize, filter: Option<&SearchFilter>) -> Result<usize> {
        let count = if let Some(model) = filter.and_then(|f| f.embedding_model.as_deref()) {
            self.embedding_count(model, filter.and_then(|f| f.collection.as_deref()))?
        } else {
            let conn = self.conn.lock();
            conn.query_row("SELECT COUNT(*) FROM embeddings", [], |row| {
                row.get::<_, i64>(0)
            })?
        };
        Ok((count.max(0) as usize)
            .saturating_mul(dim)
            .saturating_mul(std::mem::size_of::<f32>())
            .saturating_mul(2))
    }

    /// Bounded-RAM exact search over pages decoded from SQLite.
    ///
    /// Only one page is decoded at a time (subject to the LRU budget) and
    /// only `limit` scored ids are retained. The result is an exact scan, so
    /// it is used both above the memory budget and as an OOM-safe fallback.
    fn search_vector_paged(
        &self,
        vector: &[f32],
        limit: usize,
        filter: Option<&SearchFilter>,
        metric: DistanceMetric,
    ) -> Result<Vec<SearchHit>> {
        use crate::vector_cache::{ScoredId, VectorPage, streaming_top_k};

        let page_size = self.page_cache.lock().page_size(vector.len()).max(1);
        let model = filter.and_then(|f| f.embedding_model.as_deref());
        let collection = filter.and_then(|f| f.collection.as_deref());
        let total = if let Some(model) = model {
            self.embedding_count(model, collection)?.max(0) as usize
        } else {
            let conn = self.conn.lock();
            conn.query_row("SELECT COUNT(*) FROM embeddings", [], |row| {
                row.get::<_, i64>(0)
            })?
            .max(0) as usize
        };
        let namespace_input = format!("{}|{}", model.unwrap_or("*"), collection.unwrap_or("*"));
        let digest = blake3::hash(namespace_input.as_bytes());
        let bytes = digest.as_bytes();
        let namespace = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64;
        let mut best: Vec<ScoredId> = Vec::new();
        let mut page_index = 0u64;
        loop {
            let page_id = (namespace << 32) | page_index;
            let page: VectorPage = {
                let mut cache = self.page_cache.lock();
                match cache.get(page_id) {
                    Some(cached) => cached.clone(),
                    None => {
                        let loaded = self.read_vector_page(
                            page_size,
                            page_index as usize * page_size,
                            vector.len(),
                            model,
                        )?;
                        cache.insert(page_id, loaded.clone());
                        loaded
                    }
                }
            };
            if page.is_empty() {
                break;
            }
            let scored = streaming_top_k(
                page.records()
                    .iter()
                    .map(|row| (row.chunk_id, row.vector.as_slice())),
                vector,
                metric,
                limit,
            )?;
            best.extend(scored);
            best.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
            best.truncate(limit);
            page_index += 1;
            if page_index as usize * page_size >= total {
                break;
            }
        }
        let ids: Vec<i64> = best.iter().map(|scored| scored.id).collect();
        let scores: std::collections::HashMap<i64, f32> = best
            .into_iter()
            .map(|scored| (scored.id, scored.score))
            .collect();
        let mut hits = self.hits_for_ids(&ids, SearchSource::Vector)?;
        post_filter(&mut hits, filter);
        for hit in &mut hits {
            if let Some(score) = scores.get(&hit.chunk_id) {
                hit.score = *score;
            }
        }
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(limit);
        Ok(hits)
    }

    /// Reads one bounded page of decoded vectors from SQLite.
    fn read_vector_page(
        &self,
        page_size: usize,
        offset: usize,
        dim: usize,
        model: Option<&str>,
    ) -> Result<crate::vector_cache::VectorPage> {
        use crate::vector_cache::{VectorPage, VectorRecord};

        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT e.chunk_id, e.model, e.vector, e.quantization \
             FROM embeddings e \
             JOIN chunks c ON c.id = e.chunk_id \
             JOIN documents d ON d.id = c.document_id \
             ORDER BY e.chunk_id LIMIT ?1 OFFSET ?2",
        )?;
        let rows = stmt.query_map(params![page_size as i64, offset as i64], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Vec<u8>>(2)?,
                row.get::<_, String>(3)?,
            ))
        })?;
        let mut records = Vec::with_capacity(page_size.min(1024));
        for row in rows {
            let (chunk_id, stored_model, blob, quantization) = row?;
            if model.is_some_and(|wanted| wanted != stored_model) {
                continue;
            }
            let vector = decode_embedding(&blob, &quantization)?;
            if vector.len() == dim {
                records.push(VectorRecord { chunk_id, vector });
            }
        }
        Ok(VectorPage::new(records))
    }

    /// Resolves the similarity metric for a filter.
    ///
    /// Precedence: an explicit metric on the filter, then the metric stored in
    /// `collection_config` for the filter's collection, then cosine. This makes
    /// the metric configurable **per collection** without changing any call
    /// site, and keeps schema v4 files (no config rows) byte-compatible.
    fn metric_for_filter(&self, filter: Option<&SearchFilter>) -> Result<DistanceMetric> {
        if let Some(metric) = filter.and_then(|f| f.metric) {
            return Ok(metric);
        }
        let collection = filter
            .and_then(|f| f.collection.as_deref())
            .unwrap_or("default");
        self.distance_metric(collection)
    }

    /// Returns the configured distance metric for a collection.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn distance_metric(&self, collection: &str) -> Result<DistanceMetric> {
        let conn = self.conn.lock();
        let stored: Option<String> = conn
            .query_row(
                "SELECT distance_metric FROM collection_config WHERE collection = ?1",
                params![collection],
                |row| row.get(0),
            )
            .optional()?;
        Ok(stored.map_or(DistanceMetric::Cosine, |name| DistanceMetric::parse(&name)))
    }

    /// Sets the distance metric for a collection (schema v5 additive).
    ///
    /// # Errors
    /// Fails on SQLite errors or an empty collection name.
    pub fn set_distance_metric(&self, collection: &str, metric: DistanceMetric) -> Result<()> {
        if collection.trim().is_empty() {
            return Err(
                StorageError::InvalidPath("collection name must not be empty".into()).into(),
            );
        }
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO collection_config (collection, distance_metric) VALUES (?1, ?2) \
             ON CONFLICT(collection) DO UPDATE SET distance_metric = excluded.distance_metric",
            params![collection, metric.as_str()],
        )?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Security hardening (schema v7)
    // -----------------------------------------------------------------------

    /// Trust/provenance metadata of one chunk.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn chunk_security(&self, chunk_id: i64) -> Result<Option<ChunkSecurity>> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT id, trust_level, provenance, sanitized FROM chunks WHERE id = ?1",
            params![chunk_id],
            |row| {
                Ok(ChunkSecurity {
                    chunk_id: row.get(0)?,
                    trust_level: TrustLevel::parse(&row.get::<_, String>(1)?),
                    provenance: row.get(2)?,
                    sanitized: row.get::<_, i64>(3)? != 0,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    /// Most recent security findings, newest first.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn security_events(&self, limit: usize) -> Result<Vec<SecurityEvent>> {
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT id, created_at, chunk_id, document_path, pattern, action \
             FROM security_events ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit.clamp(1, 10_000) as i64], |row| {
            Ok(SecurityEvent {
                id: row.get(0)?,
                created_at: row.get(1)?,
                chunk_id: row.get(2)?,
                document_path: row.get(3)?,
                pattern: row.get(4)?,
                action: row.get(5)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Scans every chunk for indirect prompt injection, assigns a trust level
    /// from its provenance and removes invisible control characters.
    ///
    /// The scan is idempotent: already-sanitized chunks are reclassified but
    /// no new finding is logged twice for an unchanged chunk.
    ///
    /// # Errors
    /// Fails on SQLite/JSON errors.
    pub fn sanitize_bundle(&self) -> Result<SanitizationReport> {
        let mut conn = self.conn.lock();
        let rows: Vec<(i64, String, String, String, String)> = {
            let mut stmt = conn.prepare(
                "SELECT c.id, c.content, c.metadata, d.path, c.trust_level \
                 FROM chunks c JOIN documents d ON d.id = c.document_id ORDER BY c.id",
            )?;
            let mapped = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, String>(4)?,
                ))
            })?;
            let mut collected = Vec::new();
            for row in mapped {
                collected.push(row?);
            }
            collected
        };
        let mut report = SanitizationReport::default();
        let now = unix_now();
        let tx = conn.transaction()?;
        for (chunk_id, content, metadata_text, path, stored_trust) in rows {
            report.scanned += 1;
            let metadata: serde_json::Value =
                serde_json::from_str(&metadata_text).unwrap_or_else(|_| serde_json::json!({}));
            let trust = sanitizer::classify_source(&path, &metadata);
            let result = sanitizer::sanitize(&content);
            let provenance = provenance_label(&path, &metadata);
            let was_sanitized = TrustLevel::parse(&stored_trust) != trust || result.is_suspicious();
            if was_sanitized {
                tx.execute(
                    "UPDATE chunks SET content = ?1, trust_level = ?2, provenance = ?3, \
                     sanitized = 1 WHERE id = ?4",
                    params![result.text, trust.as_str(), provenance, chunk_id],
                )?;
                report.sanitized += 1;
            }
            for finding in result.findings.iter().take(16) {
                tx.execute(
                    "INSERT INTO security_events (created_at, chunk_id, document_path, pattern, action) \
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![
                        now,
                        chunk_id,
                        path,
                        finding.pattern,
                        if finding.pattern == "control_character" {
                            "removed"
                        } else {
                            "flagged"
                        }
                    ],
                )?;
                report.findings += 1;
                if finding.pattern != "control_character" {
                    report.flagged += 1;
                }
            }
        }
        tx.commit()?;
        self.invalidate_index();
        Ok(report)
    }

    /// HNSW-backed search scoped to one embedding model.
    fn search_vector_indexed(
        &self,
        vector: &[f32],
        limit: usize,
        model: &str,
        filter: Option<&SearchFilter>,
        metric: DistanceMetric,
    ) -> Result<Vec<SearchHit>> {
        let collection = filter.and_then(|f| f.collection.clone());
        let index = self.acquire_index(model, vector.len(), collection.as_deref())?;
        if index.is_empty() {
            return Ok(Vec::new());
        }
        let k = limit.saturating_mul(4).max(32);
        let candidates = index.search(vector, k)?;
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let ids: Vec<i64> = candidates.iter().map(|(chunk_id, _)| *chunk_id).collect();
        let mut hits = self.hits_for_ids(&ids, SearchSource::Vector)?;
        post_filter(&mut hits, filter);
        let stored = self.embeddings_for_ids(&ids, model)?;
        let distance_by_id: std::collections::HashMap<i64, f32> = candidates.into_iter().collect();
        for hit in &mut hits {
            // Exact re-scoring with the collection's configured metric. The
            // HNSW graph ranks by cosine distance on normalized vectors, which
            // is order-equivalent for all supported metrics, but the reported
            // score must follow the selected metric.
            if let Some(candidate) = stored.get(&hit.chunk_id) {
                hit.score = metric.score(vector, candidate)?;
            } else if let Some(distance) = distance_by_id.get(&hit.chunk_id) {
                hit.score = (1.0 - *distance).clamp(-1.0, 1.0);
            }
        }
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(limit);
        Ok(hits)
    }

    /// Decodes the stored vectors for a set of chunk ids, keyed by chunk id.
    fn embeddings_for_ids(
        &self,
        ids: &[i64],
        model: &str,
    ) -> Result<std::collections::HashMap<i64, Vec<f32>>> {
        let mut out = std::collections::HashMap::new();
        if ids.is_empty() {
            return Ok(out);
        }
        let placeholders = std::iter::repeat_n("?", ids.len())
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT chunk_id, model, vector, quantization FROM embeddings \
             WHERE chunk_id IN ({placeholders})"
        );
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params_from_iter(ids.iter().copied()), |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Vec<u8>>(2)?,
                row.get::<_, String>(3)?,
            ))
        })?;
        for row in rows {
            let (chunk_id, stored_model, blob, quantization) = row?;
            if stored_model != model {
                continue;
            }
            if let Ok(decoded) = decode_embedding(&blob, &quantization) {
                out.insert(chunk_id, decoded);
            }
        }
        Ok(out)
    }

    /// Brute-force vector scan (no model filter, or empty index paths).
    fn search_vector_scan(
        &self,
        vector: &[f32],
        limit: usize,
        filter: Option<&SearchFilter>,
        metric: DistanceMetric,
    ) -> Result<Vec<SearchHit>> {
        let model_filter = filter.and_then(|f| f.embedding_model.clone());
        let conn = self.conn.lock();
        let mut scored: Vec<SearchHit> = Vec::new();
        {
            let mut stmt = conn.prepare(
                "SELECT e.chunk_id, e.vector, e.quantization, e.model, c.document_id, c.seq, c.content, c.hierarchy_path, c.metadata, d.path, d.collection \
                 FROM embeddings e \
                 JOIN chunks c ON c.id = e.chunk_id \
                 JOIN documents d ON d.id = c.document_id",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, Vec<u8>>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, i64>(5)?,
                    row.get::<_, String>(6)?,
                    row.get::<_, String>(7)?,
                    row.get::<_, String>(8)?,
                    row.get::<_, String>(9)?,
                    row.get::<_, String>(10)?,
                ))
            })?;
            for row in rows {
                let (
                    chunk_id,
                    blob,
                    quantization,
                    model,
                    document_id,
                    seq,
                    content,
                    hierarchy_path,
                    metadata_text,
                    document_path,
                    collection,
                ) = row?;
                if let Some(wanted) = &model_filter
                    && wanted != &model
                {
                    continue;
                }
                let candidate = decode_embedding(&blob, &quantization)?;
                if candidate.len() != vector.len() {
                    continue;
                }
                let score = metric.score(vector, &candidate)?;
                let metadata: serde_json::Value =
                    serde_json::from_str(&metadata_text).unwrap_or_else(|_| serde_json::json!({}));
                let location = crate::citation::ChunkLocation::from_metadata(&metadata);
                scored.push(SearchHit {
                    chunk_id,
                    document_id,
                    document_path,
                    collection,
                    seq,
                    content,
                    hierarchy_path,
                    metadata,
                    score,
                    source: SearchSource::Vector,
                    page_number: location.page_number,
                    line_start: location.line_start,
                    line_end: location.line_end,
                });
            }
        }
        post_filter(&mut scored, filter);
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(limit);
        Ok(scored)
    }

    /// True hybrid retrieval: BM25 + vector search fused with RRF.
    ///
    /// When `vector` is `None` (or one lane yields nothing) the remaining lane
    /// is returned directly with its native scores. Hybrid hits carry RRF
    /// scores.
    ///
    /// # Errors
    /// Fails on SQLite errors or invalid parameters.
    pub fn search_hybrid(
        &self,
        query: &str,
        vector: Option<&[f32]>,
        limit: usize,
        filter: Option<&SearchFilter>,
    ) -> Result<Vec<SearchHit>> {
        self.search_hybrid_with_boost(query, vector, limit, filter, false)
    }

    /// [`Self::search_hybrid`] with knowledge-graph boosting: entities of the
    /// top candidates pull in related chunks as a third RRF list, surfacing
    /// chunks that share entities with the lexical/vector matches even when
    /// they contain none of the query terms.
    ///
    /// # Errors
    /// Fails on SQLite errors or invalid parameters.
    pub fn search_hybrid_with_boost(
        &self,
        query: &str,
        vector: Option<&[f32]>,
        limit: usize,
        filter: Option<&SearchFilter>,
        graph_boost: bool,
    ) -> Result<Vec<SearchHit>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let candidates = limit.saturating_mul(4).max(32);
        let lexical = self.search_lexical(query, candidates, filter)?;
        let vector_hits = match vector {
            Some(vector) => self.search_vector(vector, candidates, filter)?,
            None => Vec::new(),
        };
        if lexical.is_empty() && vector_hits.is_empty() {
            return Ok(Vec::new());
        }

        let mut lists: Vec<Vec<i64>> = Vec::new();
        if !lexical.is_empty() {
            lists.push(lexical.iter().map(|hit| hit.chunk_id).collect());
        }
        if !vector_hits.is_empty() {
            lists.push(vector_hits.iter().map(|hit| hit.chunk_id).collect());
        }

        // Single lane without boost: keep native scores and sources.
        if lists.len() == 1 && !graph_boost {
            let mut hits = if vector_hits.is_empty() {
                lexical
            } else {
                vector_hits
            };
            hits.truncate(limit);
            return Ok(hits);
        }

        let mut by_id: std::collections::HashMap<i64, SearchHit> = lexical
            .iter()
            .chain(vector_hits.iter())
            .cloned()
            .map(|hit| (hit.chunk_id, hit))
            .collect();

        if graph_boost {
            let seed: Vec<i64> = lists
                .iter()
                .flatten()
                .copied()
                .take(GRAPH_SEED_LIMIT)
                .collect();
            if !seed.is_empty() {
                let related = self.related_chunk_ids(&seed, candidates)?;
                let fresh: Vec<i64> = related
                    .into_iter()
                    .filter(|chunk_id| !by_id.contains_key(chunk_id))
                    .take(candidates)
                    .collect();
                if !fresh.is_empty() {
                    let graph_ids: std::collections::HashSet<i64> = fresh.iter().copied().collect();
                    for hit in self.hits_for_ids(&fresh, SearchSource::Graph)? {
                        by_id.insert(hit.chunk_id, hit);
                    }
                    lists.push(fresh);
                    // Remember the expanded ids so they can keep their
                    // `Graph` provenance in the fused output.
                    return Self::fuse_lists(lists, by_id, limit, Some(graph_ids));
                }
            }
        }

        if lists.len() == 1 {
            let mut hits = if vector_hits.is_empty() {
                lexical
            } else {
                vector_hits
            };
            hits.truncate(limit);
            return Ok(hits);
        }

        Self::fuse_lists(lists, by_id, limit, None)
    }

    /// [`Self::search_hybrid_with_boost`] followed by greedy Maximal Marginal
    /// Relevance diversity reranking.
    ///
    /// `mmr_lambda = 1.0` keeps pure relevance order; `0.0` maximizes
    /// diversity (near-duplicate chunks are suppressed for cleaner LLM
    /// context windows). Similarity uses stored embeddings when present and
    /// Jaccard token overlap as a fallback.
    ///
    /// # Errors
    /// Fails on SQLite errors or invalid parameters.
    pub fn search_hybrid_with_mmr(
        &self,
        query: &str,
        vector: Option<&[f32]>,
        limit: usize,
        filter: Option<&SearchFilter>,
        graph_boost: bool,
        mmr_lambda: f32,
    ) -> Result<Vec<SearchHit>> {
        let mut hits = self.search_hybrid_with_boost(query, vector, limit, filter, graph_boost)?;
        let mut vectors: std::collections::HashMap<i64, Vec<f32>> =
            std::collections::HashMap::new();
        for hit in &hits {
            if let Ok(Some((_, vector))) = self.embedding(hit.chunk_id) {
                vectors.insert(hit.chunk_id, vector);
            }
        }
        hits = crate::search::mmr_rerank(hits, mmr_lambda, |a, b| {
            match (vectors.get(&a.chunk_id), vectors.get(&b.chunk_id)) {
                (Some(va), Some(vb)) => crate::search::cosine_similarity(va, vb)
                    .unwrap_or(0.0)
                    .max(0.0),
                _ => jaccard_similarity(&a.content, &b.content),
            }
        });
        Ok(hits)
    }

    /// Ranks the id lists with RRF and materializes hits; ids present only in
    /// the graph-expansion list keep their `Graph` source.
    fn fuse_lists(
        lists: Vec<Vec<i64>>,
        by_id: std::collections::HashMap<i64, SearchHit>,
        limit: usize,
        graph_only: Option<std::collections::HashSet<i64>>,
    ) -> Result<Vec<SearchHit>> {
        let refs: Vec<&[i64]> = lists.iter().map(Vec::as_slice).collect();
        let fused = rrf_fuse(&refs, DEFAULT_RRF_K)?;
        let mut out: Vec<SearchHit> = Vec::with_capacity(limit);
        for (chunk_id, score) in fused {
            if let Some(hit) = by_id.get(&chunk_id) {
                let source = match graph_only.as_ref() {
                    Some(graph_ids) if graph_ids.contains(&chunk_id) => SearchSource::Graph,
                    _ => SearchSource::Hybrid,
                };
                out.push(SearchHit {
                    score: score as f32,
                    source,
                    ..hit.clone()
                });
                if out.len() == limit {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Chunks sharing at least one entity with any of `seed_ids`, ordered by
    /// shared-entity count (descending), ties by ascending id.
    fn related_chunk_ids(&self, seed_ids: &[i64], limit: usize) -> Result<Vec<i64>> {
        if seed_ids.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let placeholders = std::iter::repeat_n("?", seed_ids.len())
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT ce2.chunk_id \
             FROM chunk_entities ce1 \
             JOIN chunk_entities ce2 ON ce2.entity_id = ce1.entity_id AND ce2.chunk_id != ce1.chunk_id \
             WHERE ce1.chunk_id IN ({placeholders}) \
             GROUP BY ce2.chunk_id \
             ORDER BY COUNT(*) DESC, ce2.chunk_id ASC \
             LIMIT ?{}",
            seed_ids.len() + 1
        );
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(&sql)?;
        let bindings = seed_ids
            .iter()
            .copied()
            .chain(std::iter::once(limit as i64));
        let rows = stmt.query_map(params_from_iter(bindings), |row| row.get::<_, i64>(0))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Fetches chunk rows (joined with their document path) for explicit ids.
    fn hits_for_ids(&self, ids: &[i64], source: SearchSource) -> Result<Vec<SearchHit>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = std::iter::repeat_n("?", ids.len())
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT c.id, c.document_id, d.path, d.collection, c.seq, c.content, c.hierarchy_path, c.metadata \
             FROM chunks c \
             JOIN documents d ON d.id = c.document_id \
             WHERE c.id IN ({placeholders})"
        );
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params_from_iter(ids.iter().copied()), |row| {
            let metadata: serde_json::Value = serde_json::from_str(&row.get::<_, String>(7)?)
                .unwrap_or_else(|_| serde_json::json!({}));
            let location = crate::citation::ChunkLocation::from_metadata(&metadata);
            Ok(SearchHit {
                chunk_id: row.get(0)?,
                document_id: row.get(1)?,
                document_path: row.get(2)?,
                collection: row.get(3)?,
                seq: row.get(4)?,
                content: row.get(5)?,
                hierarchy_path: row.get(6)?,
                metadata,
                score: 0.0,
                source,
                page_number: location.page_number,
                line_start: location.line_start,
                line_end: location.line_end,
            })
        })?;
        let mut out = Vec::with_capacity(ids.len());
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // HNSW index lifecycle
    // -----------------------------------------------------------------------

    /// Returns the cached in-memory index for `model` + `collection` when it
    /// exists and is still fresh (embedding count unchanged since another
    /// handle last wrote).
    fn cached_index(
        &self,
        model: &str,
        dim: usize,
        collection: Option<&str>,
    ) -> Result<Option<Arc<HnswIndex>>> {
        let index = {
            let slot = self.index_slot.lock();
            match &*slot {
                IndexSlot::Ready {
                    model: cached,
                    collection: cached_collection,
                    index,
                } if cached.as_str() == model
                    && cached_collection.as_deref() == collection
                    && index.dim() == dim =>
                {
                    Arc::clone(index)
                }
                _ => return Ok(None),
            }
        };
        let count = self.embedding_count(model, collection)?;
        if count != index.len() as i64 {
            return Ok(None);
        }
        Ok(Some(index))
    }

    /// Loads the persisted graph blob for `model` + `collection`, if any.
    /// Unreadable blobs are logged and treated as absent (rebuild follows).
    fn load_index_blob(&self, model: &str, collection: Option<&str>) -> Result<Option<HnswIndex>> {
        let conn = self.conn.lock();
        let row = conn
            .query_row(
                "SELECT graph FROM vector_index WHERE collection = ?1 AND model = ?2",
                params![index_key(collection), model],
                |row| row.get::<_, Vec<u8>>(0),
            )
            .optional()?;
        drop(conn);
        match row {
            None => Ok(None),
            Some(blob) => match HnswIndex::decode(&blob) {
                Ok(index) => Ok(Some(index)),
                Err(error) => {
                    debug!(model, %error, "persisted vector index unreadable; rebuilding");
                    Ok(None)
                }
            },
        }
    }

    /// Builds the HNSW graph from the stored embeddings of `model`, scoped
    /// to `collection`, decoding both `f32` and `int8` rows.
    fn build_index(&self, model: &str, dim: usize, collection: Option<&str>) -> Result<HnswIndex> {
        let sql = format!(
            "SELECT e.chunk_id, e.vector, e.quantization \
             FROM embeddings e \
             JOIN chunks c ON c.id = e.chunk_id \
             JOIN documents d ON d.id = c.document_id \
             WHERE e.model = ?1{}",
            collection_clause(collection)
        );
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(
            rusqlite::params_from_iter(model_collection_params(model, collection)),
            |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, Vec<u8>>(1)?,
                    row.get::<_, String>(2)?,
                ))
            },
        )?;
        let mut index = HnswIndex::new(dim, HnswParams::default())?;
        for row in rows {
            let (chunk_id, blob, quantization) = row?;
            match decode_embedding(&blob, &quantization) {
                Ok(vector) if vector.len() == dim => {
                    index.insert(chunk_id, &vector)?;
                }
                Ok(_) => {
                    debug!(
                        model,
                        chunk_id, "skipping embedding with mismatched dimension"
                    );
                }
                Err(error) => return Err(error),
            }
        }
        Ok(index)
    }

    /// Sum of stored vector blob sizes in bytes (bench/UI metric).
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn embedding_blob_bytes(&self) -> Result<i64> {
        let conn = self.conn.lock();
        let bytes: i64 = conn.query_row(
            "SELECT COALESCE(SUM(LENGTH(vector)), 0) FROM embeddings",
            [],
            |row| row.get(0),
        )?;
        Ok(bytes)
    }

    fn embedding_count(&self, model: &str, collection: Option<&str>) -> Result<i64> {
        let conn = self.conn.lock();
        let sql = format!(
            "SELECT COUNT(*) FROM embeddings e \
             JOIN chunks c ON c.id = e.chunk_id \
             JOIN documents d ON d.id = c.document_id \
             WHERE e.model = ?1{}",
            collection_clause(collection)
        );
        let count: i64 = conn.query_row(
            &sql,
            rusqlite::params_from_iter(model_collection_params(model, collection)),
            |row| row.get(0),
        )?;
        Ok(count)
    }

    fn model_dim(&self, model: &str, collection: Option<&str>) -> Result<Option<i64>> {
        let conn = self.conn.lock();
        let sql = format!(
            "SELECT MIN(e.dim) FROM embeddings e \
             JOIN chunks c ON c.id = e.chunk_id \
             JOIN documents d ON d.id = c.document_id \
             WHERE e.model = ?1{}",
            collection_clause(collection)
        );
        let dim: Option<i64> = conn
            .query_row(
                &sql,
                rusqlite::params_from_iter(model_collection_params(model, collection)),
                |row| row.get(0),
            )
            .optional()?
            .flatten();
        Ok(dim)
    }

    /// Lazily loads (from the persisted blob) or builds the HNSW index for
    /// `model` scoped to `collection`, and caches it on this handle.
    fn acquire_index(
        &self,
        model: &str,
        dim: usize,
        collection: Option<&str>,
    ) -> Result<Arc<HnswIndex>> {
        if let Some(index) = self.cached_index(model, dim, collection)? {
            return Ok(index);
        }
        let count = self.embedding_count(model, collection)?;
        let index = match self.load_index_blob(model, collection)? {
            Some(loaded) if loaded.dim() == dim && loaded.len() as i64 == count => Arc::new(loaded),
            _ => Arc::new(self.build_index(model, dim, collection)?),
        };
        let mut slot = self.index_slot.lock();
        *slot = IndexSlot::Ready {
            model: model.to_owned(),
            collection: collection.map(str::to_owned),
            index: Arc::clone(&index),
        };
        Ok(index)
    }

    /// Serializes the current HNSW graph for `model` (all collections) into
    /// the `vector_index` table. See [`Self::persist_vector_index_for`].
    ///
    /// # Errors
    /// Fails on SQLite errors or graph (de)serialization failures.
    pub fn persist_vector_index(&self, model: &str) -> Result<usize> {
        self.persist_vector_index_for(model, None)
    }

    /// Serializes the HNSW graph of one collection into `vector_index`.
    /// `None` persists the cross-collection graph of the model.
    ///
    /// # Errors
    /// Fails on SQLite errors or graph (de)serialization failures.
    pub fn persist_vector_index_for(&self, model: &str, collection: Option<&str>) -> Result<usize> {
        let Some(dim) = self.model_dim(model, collection)? else {
            debug!(model, "no embeddings for model; nothing to persist");
            return Ok(0);
        };
        let index = self.acquire_index(model, dim as usize, collection)?;
        let blob = index.encode();
        let count = index.len() as i64;
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT INTO vector_index (collection, model, dim, built_at, chunk_count, graph) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6) \
             ON CONFLICT(collection, model) DO UPDATE \
             SET dim = excluded.dim, built_at = excluded.built_at, \
                 chunk_count = excluded.chunk_count, graph = excluded.graph",
            params![index_key(collection), model, dim, unix_now(), count, blob],
        )?;
        tx.commit()?;
        debug!(model, nodes = count, "vector index persisted");
        Ok(index.len())
    }

    /// Metadata of the persisted HNSW graph for `model`, if any.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn vector_index_info(&self, model: &str) -> Result<Option<VectorIndexInfo>> {
        self.vector_index_info_for(model, None)
    }

    /// Metadata of the persisted HNSW graph for `model` in `collection`.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn vector_index_info_for(
        &self,
        model: &str,
        collection: Option<&str>,
    ) -> Result<Option<VectorIndexInfo>> {
        let conn = self.conn.lock();
        let row = conn
            .query_row(
                "SELECT dim, chunk_count, built_at FROM vector_index WHERE collection = ?1 AND model = ?2",
                params![index_key(collection), model],
                |row| {
                    Ok(VectorIndexInfo {
                        dim: row.get(0)?,
                        chunk_count: row.get(1)?,
                        built_at: row.get(2)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    // -----------------------------------------------------------------------
    // Embeddings
    // -----------------------------------------------------------------------

    /// Stores (or replaces) the `f32` embedding of a chunk for `model`.
    ///
    /// Enforces dimension consistency per model: once a model has vectors of
    /// dimension `d` in the store, only `d`-dimensional vectors are accepted.
    /// Any write invalidates the cached HNSW graph.
    ///
    /// # Errors
    /// Fails on SQLite errors, an unknown chunk, or invalid vector parameters.
    pub fn set_embedding(&self, chunk_id: i64, model: &str, vector: &[f32]) -> Result<()> {
        if model.trim().is_empty() {
            return Err(
                StorageError::InvalidEmbedding("model name must not be empty".into()).into(),
            );
        }
        if vector.is_empty() {
            return Err(StorageError::InvalidEmbedding("vector must not be empty".into()).into());
        }
        if vector.iter().any(|value| !value.is_finite()) {
            return Err(
                StorageError::InvalidEmbedding("vector contains non-finite values".into()).into(),
            );
        }
        let conn = self.conn.lock();
        let existing_dims: Vec<i64> = {
            let mut stmt = conn.prepare("SELECT DISTINCT dim FROM embeddings WHERE model = ?1")?;
            let rows = stmt.query_map(params![model], |row| row.get::<_, i64>(0))?;
            let mut dims = Vec::new();
            for row in rows {
                dims.push(row?);
            }
            dims
        };
        for dim in existing_dims {
            if dim != vector.len() as i64 {
                return Err(StorageError::InvalidEmbedding(format!(
                    "model {model} already has embeddings of dimension {dim}; refusing dimension {}",
                    vector.len()
                ))
                .into());
            }
        }
        let exists: i64 = conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM chunks WHERE id = ?1)",
            params![chunk_id],
            |row| row.get(0),
        )?;
        if exists == 0 {
            return Err(StorageError::ChunkNotFound(format!("id {chunk_id}")).into());
        }
        // Store either as plain little-endian f32 or as an affine int8 blob
        // (~75% smaller for 384+ dims); scans and the HNSW builder decode both.
        let (blob, quantization) = if self.quantize_int8 {
            (
                crate::quantize::encode_i8(&crate::quantize::quantize_f32(vector)),
                "i8",
            )
        } else {
            (encode_f32(vector), "f32")
        };
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, dim, quantization, vector) \
             VALUES (?1, ?2, ?3, ?4, ?5) \
             ON CONFLICT(chunk_id) DO UPDATE \
             SET model = excluded.model, dim = excluded.dim, quantization = excluded.quantization, \
                 vector = excluded.vector",
            params![chunk_id, model, vector.len() as i64, quantization, blob],
        )?;
        drop(conn);
        let mut slot = self.index_slot.lock();
        if matches!(&*slot, IndexSlot::Ready { model: cached, .. } if cached.as_str() == model) {
            *slot = IndexSlot::Empty;
        }
        Ok(())
    }

    /// Fetches the stored embedding of a chunk as `(model, vector)`,
    /// transparently dequantizing `int8` rows.
    ///
    /// # Errors
    /// Fails on SQLite errors or a corrupt vector blob.
    pub fn embedding(&self, chunk_id: i64) -> Result<Option<(String, Vec<f32>)>> {
        let conn = self.conn.lock();
        let row = conn
            .query_row(
                "SELECT model, vector, quantization FROM embeddings WHERE chunk_id = ?1",
                params![chunk_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, Vec<u8>>(1)?,
                        row.get::<_, String>(2)?,
                    ))
                },
            )
            .optional()?;
        match row {
            Some((model, blob, quantization)) => {
                Ok(Some((model, decode_embedding(&blob, &quantization)?)))
            }
            None => Ok(None),
        }
    }

    /// Stores a vector using schema v8 1-bit sign packing (`bin1`).
    ///
    /// Binary rows coexist with `f32`/`i8` rows and can be searched with
    /// [`Self::search_binary`]. Existing dimension consistency rules apply.
    ///
    /// # Errors
    /// Fails on invalid vectors, unknown chunks or SQLite errors.
    pub fn set_embedding_binary(&self, chunk_id: i64, model: &str, vector: &[f32]) -> Result<()> {
        if model.trim().is_empty() || vector.is_empty() {
            return Err(StorageError::InvalidEmbedding(
                "model and vector must not be empty".into(),
            )
            .into());
        }
        if vector.iter().any(|value| !value.is_finite()) {
            return Err(
                StorageError::InvalidEmbedding("vector contains non-finite values".into()).into(),
            );
        }
        let blob = crate::quantize::encode_binary(vector);
        let conn = self.conn.lock();
        let exists: i64 = conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM chunks WHERE id = ?1)",
            params![chunk_id],
            |row| row.get(0),
        )?;
        if exists == 0 {
            return Err(StorageError::ChunkNotFound(format!("id {chunk_id}")).into());
        }
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, dim, quantization, vector) \
             VALUES (?1, ?2, ?3, 'bin1', ?4) \
             ON CONFLICT(chunk_id) DO UPDATE SET model = excluded.model, \
             dim = excluded.dim, quantization = 'bin1', vector = excluded.vector",
            params![chunk_id, model, vector.len() as i64, blob],
        )?;
        drop(conn);
        self.invalidate_index();
        Ok(())
    }

    /// Exact Hamming-ranked search over 1-bit vectors.
    ///
    /// Returns higher-is-better similarity in `[0, 1]`; non-binary rows are
    /// ignored. Results pass through the standard metadata filter.
    ///
    /// # Errors
    /// Fails on invalid queries, corrupt blobs or SQLite errors.
    pub fn search_binary(
        &self,
        query: &[f32],
        limit: usize,
        filter: Option<&SearchFilter>,
    ) -> Result<Vec<SearchHit>> {
        if query.is_empty() || query.iter().any(|value| !value.is_finite()) {
            return Err(StorageError::InvalidEmbedding(
                "query vector must be non-empty and finite".into(),
            )
            .into());
        }
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query_words = crate::quantize::quantize_binary(query);
        let model_filter = filter.and_then(|value| value.embedding_model.as_deref());
        let sql = if model_filter.is_some() {
            "SELECT e.chunk_id, e.vector, c.document_id, d.path, d.collection, c.seq, \
                    c.content, c.hierarchy_path, c.metadata \
             FROM embeddings e JOIN chunks c ON c.id = e.chunk_id \
             JOIN documents d ON d.id = c.document_id \
             WHERE e.quantization = 'bin1' AND e.model = ?1"
        } else {
            "SELECT e.chunk_id, e.vector, c.document_id, d.path, d.collection, c.seq, \
                    c.content, c.hierarchy_path, c.metadata \
             FROM embeddings e JOIN chunks c ON c.id = e.chunk_id \
             JOIN documents d ON d.id = c.document_id \
             WHERE e.quantization = 'bin1'"
        };
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(sql)?;
        let owned_model = model_filter.map(str::to_string);
        let params: Vec<&dyn rusqlite::ToSql> = match &owned_model {
            Some(model) => vec![model],
            None => Vec::new(),
        };
        let rows = stmt.query_map(params.as_slice(), |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, Vec<u8>>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, i64>(5)?,
                row.get::<_, String>(6)?,
                row.get::<_, String>(7)?,
                row.get::<_, String>(8)?,
            ))
        })?;
        let mut hits = Vec::new();
        for row in rows {
            let (
                chunk_id,
                blob,
                document_id,
                document_path,
                collection,
                seq,
                content,
                hierarchy_path,
                metadata_text,
            ) = row?;
            let (dim, words) = crate::quantize::decode_binary(&blob)?;
            if dim != query.len() {
                continue;
            }
            let score = crate::quantize::binary_similarity(&query_words, &words, dim)?;
            let metadata: serde_json::Value =
                serde_json::from_str(&metadata_text).unwrap_or_else(|_| serde_json::json!({}));
            let location = crate::citation::ChunkLocation::from_metadata(&metadata);
            hits.push(SearchHit {
                chunk_id,
                document_id,
                document_path,
                collection,
                seq,
                content,
                hierarchy_path,
                metadata,
                score,
                source: SearchSource::Vector,
                page_number: location.page_number,
                line_start: location.line_start,
                line_end: location.line_end,
            });
        }
        drop(stmt);
        drop(conn);
        post_filter(&mut hits, filter);
        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.chunk_id.cmp(&b.chunk_id))
        });
        hits.truncate(limit);
        Ok(hits)
    }

    /// Compacts every non-binary vector of `model` into 1-bit sign blobs.
    ///
    /// Returns the number of rows converted. Already-binary rows are kept as
    /// they are, so the operation is idempotent.
    ///
    /// # Errors
    /// Fails on corrupt blobs or SQLite errors.
    pub fn compact_embeddings_to_binary(&self, model: &str) -> Result<usize> {
        let conn = self.conn.lock();
        let rows: Vec<(i64, Vec<u8>, String)> = {
            let mut stmt = conn.prepare(
                "SELECT chunk_id, vector, quantization FROM embeddings \
                 WHERE model = ?1 AND quantization != 'bin1'",
            )?;
            let mapped = stmt.query_map(params![model], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, Vec<u8>>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })?;
            let mut collected = Vec::new();
            for row in mapped {
                collected.push(row?);
            }
            collected
        };
        let mut converted = 0usize;
        for (chunk_id, blob, quantization) in rows {
            let vector = decode_embedding(&blob, &quantization)?;
            let binary = crate::quantize::encode_binary(&vector);
            conn.execute(
                "UPDATE embeddings SET quantization = 'bin1', vector = ?1 WHERE chunk_id = ?2",
                params![binary, chunk_id],
            )?;
            converted += 1;
        }
        drop(conn);
        self.invalidate_index();
        Ok(converted)
    }

    /// Read-only lexical search over a named snapshot's captured chunks.
    ///
    /// The live bundle is never modified or rolled back. Embeddings are not
    /// stored in snapshots, so this lane is intentionally lexical; results
    /// carry the snapshot's hierarchy and metadata.
    ///
    /// # Errors
    /// Fails when the snapshot is missing, corrupt, or SQLite fails.
    pub fn search_as_of(&self, name: &str, query: &str, limit: usize) -> Result<Vec<SearchHit>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock();
        let payload: Option<Vec<u8>> = conn
            .query_row(
                "SELECT payload FROM snapshots WHERE name = ?1",
                params![name],
                |row| row.get(0),
            )
            .optional()?;
        drop(conn);
        let payload = payload.ok_or_else(|| {
            KivaraError::Storage(StorageError::SnapshotNotFound(name.to_string()))
        })?;
        let snapshot: crate::snapshot::SnapshotPayload =
            serde_json::from_slice(&payload).map_err(|error| {
                KivaraError::Storage(StorageError::InvalidBundleState(format!(
                    "corrupt snapshot payload: {error}"
                )))
            })?;
        let terms: Vec<String> = query
            .split(|ch: char| !ch.is_alphanumeric())
            .filter(|term| term.chars().count() >= 2)
            .map(|term| term.to_lowercase())
            .collect();
        let mut hits: Vec<SearchHit> = snapshot
            .chunks
            .iter()
            .enumerate()
            .filter_map(|(index, chunk)| {
                let lowered = chunk.content.to_lowercase();
                let score = terms
                    .iter()
                    .filter(|term| lowered.contains(term.as_str()))
                    .count() as f32;
                if score == 0.0 {
                    return None;
                }
                let metadata: serde_json::Value =
                    serde_json::from_str(&chunk.metadata).unwrap_or_else(|_| json!({}));
                let location = crate::citation::ChunkLocation::from_metadata(&metadata);
                Some(SearchHit {
                    chunk_id: index as i64 + 1,
                    document_id: 0,
                    document_path: chunk.document_path.clone(),
                    collection: chunk.collection.clone(),
                    seq: chunk.seq,
                    content: chunk.content.clone(),
                    hierarchy_path: chunk.hierarchy_path.clone(),
                    metadata,
                    score,
                    source: SearchSource::Lexical,
                    page_number: location.page_number,
                    line_start: location.line_start,
                    line_end: location.line_end,
                })
            })
            .collect();
        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.document_path.cmp(&b.document_path))
                .then_with(|| a.seq.cmp(&b.seq))
        });
        hits.truncate(limit);
        Ok(hits)
    }

    /// Returns `(chunk_id, content)` pairs still missing an embedding for
    /// `model`, oldest first. This is the work list for batched embedding.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn missing_embedding_chunk_ids(
        &self,
        model: &str,
        limit: usize,
    ) -> Result<Vec<(i64, String)>> {
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT c.id, c.content FROM chunks c \
             LEFT JOIN embeddings e ON e.chunk_id = c.id AND e.model = ?1 \
             WHERE e.chunk_id IS NULL \
             ORDER BY c.id \
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![model, limit as i64], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Documents & housekeeping
    // -----------------------------------------------------------------------

    /// Lists all documents in ingestion order.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn list_documents(&self) -> Result<Vec<DocumentInfo>> {
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT id, path, kind, blake3_hash, byte_len, chunk_count FROM documents ORDER BY id",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(DocumentInfo {
                id: row.get(0)?,
                path: row.get(1)?,
                kind: row.get(2)?,
                blake3_hash: row.get(3)?,
                byte_len: row.get(4)?,
                chunk_count: row.get(5)?,
            })
        })?;
        let mut documents = Vec::new();
        for row in rows {
            documents.push(row?);
        }
        Ok(documents)
    }

    /// Deletes a document and (via foreign keys) its chunks, FTS entries,
    /// graph edges and embeddings. Returns `true` when a row was removed.
    /// Orphaned entity rows are pruned in the same transaction and the cached
    /// HNSW graph is invalidated.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn delete_document(&self, path: &str) -> Result<bool> {
        self.delete_document_in_collection(path, None)
    }

    /// Deletes a document from a specific collection (`None` = every
    /// collection sharing the path). Graph integrity is preserved: orphaned
    /// entities are removed in the same transaction and the cached HNSW
    /// graph is invalidated.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn delete_document_in_collection(
        &self,
        path: &str,
        collection: Option<&str>,
    ) -> Result<bool> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        let deleted = match collection {
            Some(collection) => tx.execute(
                "DELETE FROM documents WHERE path = ?1 AND collection = ?2",
                params![path, collection],
            )?,
            None => tx.execute("DELETE FROM documents WHERE path = ?1", params![path])?,
        };
        // Prune entities that no longer have any chunk links (cascades
        // removed chunk_entities rows; entities without links are orphaned).
        tx.execute(
            "DELETE FROM entities WHERE NOT EXISTS ( \
                 SELECT 1 FROM chunk_entities ce WHERE ce.entity_id = entities.id \
             )",
            [],
        )?;
        tx.commit()?;
        *self.index_slot.lock() = IndexSlot::Empty;
        Ok(deleted > 0)
    }

    /// Lists the logical collections present in the store, sorted by name.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn collections(&self) -> Result<Vec<String>> {
        let conn = self.conn.lock();
        let mut stmt =
            conn.prepare("SELECT DISTINCT collection FROM documents ORDER BY collection")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Aggregate statistics for a single collection (`None` = all
    /// collections, equivalent to [`Self::stats`]).
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn stats_in_collection(&self, collection: Option<&str>) -> Result<Stats> {
        let conn = self.conn.lock();
        let collection = collection.unwrap_or("");
        let (documents, chunks, embeddings, entities, total_chars) = if collection.is_empty() {
            conn.query_row(
                "SELECT (SELECT COUNT(*) FROM documents), \
                        (SELECT COUNT(*) FROM chunks), \
                        (SELECT COUNT(*) FROM embeddings), \
                        (SELECT COUNT(*) FROM entities), \
                        (SELECT COALESCE(SUM(char_len), 0) FROM chunks)",
                [],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                    ))
                },
            )?
        } else {
            conn.query_row(
                "SELECT (SELECT COUNT(*) FROM documents d WHERE d.collection = ?1), \
                        (SELECT COUNT(*) FROM chunks c JOIN documents d ON d.id = c.document_id WHERE d.collection = ?1), \
                        (SELECT COUNT(*) FROM embeddings e JOIN chunks c ON c.id = e.chunk_id JOIN documents d ON d.id = c.document_id WHERE d.collection = ?1), \
                        (SELECT COUNT(*) FROM entities), \
                        (SELECT COALESCE(SUM(c.char_len), 0) FROM chunks c JOIN documents d ON d.id = c.document_id WHERE d.collection = ?1)",
                params![collection],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?)),
            )?
        };
        let file_bytes = self
            .path
            .as_ref()
            .and_then(|path| std::fs::metadata(path).ok())
            .map(|meta| meta.len());
        Ok(Stats {
            documents,
            chunks,
            embeddings,
            entities,
            total_chars,
            file_bytes,
            schema_version: SCHEMA_VERSION,
        })
    }

    /// Aggregate statistics across all collections. See
    /// [`Self::stats_in_collection`].
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn stats(&self) -> Result<Stats> {
        self.stats_in_collection(None)
    }

    /// Runs the FTS5 `integrity-check` command, verifying the full-text index
    /// is exactly consistent with the `chunks` table.
    ///
    /// # Errors
    /// Fails when the FTS index has drifted from the content table.
    pub fn check_fts_integrity(&self) -> Result<()> {
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')",
            [],
        )?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Doctor: crash recovery & self-healing
    // -----------------------------------------------------------------------

    /// Full health report of the `.kiv` file: SQLite integrity, foreign-key
    /// violations, FTS5 consistency, KVHX graph validity (decode, dimension
    /// match, dangling chunk ids) and knowledge-graph orphans.
    ///
    /// # Errors
    /// Fails on SQLite errors unrelated to the checked subsystems.
    pub fn diagnose(&self) -> Result<DoctorReport> {
        let mut issues: Vec<DoctorIssue> = Vec::new();

        let blobs = {
            let conn = self.conn.lock();

            // 1. SQLite page-level integrity.
            let mut stmt = conn.prepare("PRAGMA integrity_check")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let status: String = row.get(0)?;
                if status != "ok" {
                    issues.push(DoctorIssue {
                        component: "integrity".into(),
                        detail: status,
                        repairable: false,
                    });
                }
            }
            drop(rows);
            drop(stmt);

            // 2. Foreign-key violations.
            let mut stmt = conn.prepare("PRAGMA foreign_key_check")?;
            let mut rows = stmt.query([])?;
            let mut violations = 0usize;
            while rows.next()?.is_some() {
                violations += 1;
            }
            drop(rows);
            drop(stmt);
            if violations > 0 {
                issues.push(DoctorIssue {
                    component: "foreign_keys".into(),
                    detail: format!("{violations} foreign-key violation(s)"),
                    repairable: false,
                });
            }

            // 3. FTS5 index consistency (external content vs chunks).
            if let Err(error) = conn.execute(
                "INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')",
                [],
            ) {
                issues.push(DoctorIssue {
                    component: "fts5".into(),
                    detail: format!("full-text index inconsistent with chunks: {error}"),
                    repairable: true,
                });
            }

            // 4. Collect KVHX blobs for validation outside the lock.
            let mut stmt = conn.prepare(
                "SELECT collection, model, dim, graph FROM vector_index ORDER BY collection, model",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, Vec<u8>>(3)?,
                ))
            })?;
            rows.collect::<std::result::Result<Vec<_>, rusqlite::Error>>()?
        };

        // 5. KVHX validation (decode, dimension match, dangling chunk ids).
        for (collection, model, dim, blob) in blobs {
            let scope = if collection.is_empty() {
                format!("{model} (all collections)")
            } else {
                format!("{collection}/{model}")
            };
            match HnswIndex::decode(&blob) {
                Err(error) => issues.push(DoctorIssue {
                    component: "kvhx".into(),
                    detail: format!("unreadable graph for {scope}: {error}"),
                    repairable: true,
                }),
                Ok(index) => {
                    let dangling: Vec<i64> = index
                        .chunk_ids()
                        .filter(|chunk_id| !self.chunk_exists(*chunk_id).unwrap_or(true))
                        .collect();
                    if !dangling.is_empty() {
                        issues.push(DoctorIssue {
                            component: "kvhx".into(),
                            detail: format!(
                                "graph for {scope} references missing chunks: {dangling:?}"
                            ),
                            repairable: true,
                        });
                    }
                    if let Some(actual) = self.model_dim(&model, collection_opt(&collection))?
                        && actual != dim
                    {
                        issues.push(DoctorIssue {
                            component: "kvhx".into(),
                            detail: format!(
                                "graph for {scope} has dim {dim} but embeddings have dim {actual}"
                            ),
                            repairable: true,
                        });
                    }
                }
            }
        }

        // 6. Orphaned knowledge-graph entities.
        let orphans = self.orphaned_entity_count()?;
        if orphans > 0 {
            issues.push(DoctorIssue {
                component: "graph".into(),
                detail: format!("{orphans} orphaned entity row(s)"),
                repairable: true,
            });
        }

        let stats = self.stats()?;
        Ok(DoctorReport {
            healthy: issues.is_empty(),
            issues,
            collections: self.collections()?,
            documents: stats.documents,
            chunks: stats.chunks,
            embeddings: stats.embeddings,
            entities: stats.entities,
        })
    }

    /// Self-heals every repairable issue found by [`Self::diagnose`]:
    /// rebuilds the FTS5 index from `chunks`, deletes invalid/stale KVHX
    /// blobs (they rebuild lazily on the next vector search), prunes orphaned
    /// knowledge-graph rows, then compacts the file with
    /// `wal_checkpoint(TRUNCATE)` + `VACUUM`. Returns the number of repairs.
    ///
    /// # Errors
    /// Fails on SQLite errors or graph (de)serialization failures.
    pub fn repair(&self) -> Result<usize> {
        let mut fixed = 0usize;
        {
            let conn = self.conn.lock();

            // 1. FTS5 rebuild when inconsistent.
            if conn
                .execute(
                    "INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')",
                    [],
                )
                .is_err()
            {
                conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')", [])?;
                fixed += 1;
                debug!("doctor: rebuilt fts5 index from chunks");
            }

            // 2. Knowledge-graph orphan pruning.
            let edges = conn.execute(
                "DELETE FROM chunk_entities WHERE chunk_id NOT IN (SELECT id FROM chunks)",
                [],
            )?;
            let entities = conn.execute(
                "DELETE FROM entities WHERE NOT EXISTS ( \
                     SELECT 1 FROM chunk_entities ce WHERE ce.entity_id = entities.id \
                 )",
                [],
            )?;
            if edges > 0 || entities > 0 {
                fixed += 1;
                debug!(edges, entities, "doctor: pruned knowledge-graph orphans");
            }
        }
        *self.index_slot.lock() = IndexSlot::Empty;

        // 3. KVHX validation + deletion OUTSIDE the connection lock
        // (chunk_exists re-locks the non-reentrant mutex).
        let blobs = {
            let conn = self.conn.lock();
            let mut stmt = conn.prepare(
                "SELECT collection, model, dim, graph FROM vector_index ORDER BY collection, model",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, Vec<u8>>(3)?,
                ))
            })?;
            rows.collect::<std::result::Result<Vec<_>, rusqlite::Error>>()?
        };
        let mut invalid: Vec<(String, String)> = Vec::new();
        for (collection, model, dim, blob) in blobs {
            let healthy = HnswIndex::decode(&blob).is_ok_and(|index| {
                index.dim() == dim as usize
                    && index
                        .chunk_ids()
                        .all(|chunk_id| self.chunk_exists(chunk_id).unwrap_or(true))
            });
            if !healthy {
                invalid.push((collection, model));
            }
        }
        if !invalid.is_empty() {
            let conn = self.conn.lock();
            for (collection, model) in &invalid {
                conn.execute(
                    "DELETE FROM vector_index WHERE collection = ?1 AND model = ?2",
                    params![collection, model],
                )?;
            }
            fixed += invalid.len();
            debug!(count = invalid.len(), "doctor: deleted invalid kvhx blobs");
        }

        // 4. Compact: rebuild the database file, then truncate the WAL
        // (checkpoint must run after VACUUM, which re-writes the WAL).
        {
            let conn = self.conn.lock();
            conn.execute("VACUUM", [])?;
            conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_row| Ok(()))?;
        }
        Ok(fixed)
    }

    fn chunk_exists(&self, chunk_id: i64) -> Result<bool> {
        let conn = self.conn.lock();
        let exists: i64 = conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM chunks WHERE id = ?1)",
            params![chunk_id],
            |row| row.get(0),
        )?;
        Ok(exists != 0)
    }

    fn orphaned_entity_count(&self) -> Result<i64> {
        let conn = self.conn.lock();
        let orphans: i64 = conn.query_row(
            "SELECT COUNT(*) FROM entities e WHERE NOT EXISTS ( \
                 SELECT 1 FROM chunk_entities ce WHERE ce.entity_id = e.id \
             )",
            [],
            |row| row.get(0),
        )?;
        Ok(orphans)
    }

    /// Builds the bounded entity adjacency map used by multi-hop traversal.
    ///
    /// Two entities are neighbours when they occur in the same chunk. The
    /// edge carries the justifying chunk id for path explanations.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn entity_adjacency(&self) -> Result<crate::graph::EntityAdjacency> {
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT a.key, b.key, ce_b.chunk_id \
             FROM chunk_entities ce_a \
             JOIN entities a ON a.id = ce_a.entity_id \
             JOIN chunk_entities ce_b ON ce_b.chunk_id = ce_a.chunk_id \
             JOIN entities b ON b.id = ce_b.entity_id \
             WHERE a.id != b.id \
             ORDER BY a.key, b.key, ce_b.chunk_id \
             LIMIT 20000",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
            ))
        })?;
        let mut adjacency = crate::graph::EntityAdjacency::new();
        for row in rows {
            let (from, to, chunk_id) = row?;
            adjacency.entry(from).or_default().push((to, chunk_id));
        }
        Ok(adjacency)
    }

    /// Finds explained multi-hop paths starting from entity keys.
    ///
    /// # Errors
    /// Fails on SQLite errors while building the adjacency map.
    pub fn multi_hop_paths(
        &self,
        seeds: &[String],
        max_hops: u8,
        limit: usize,
    ) -> Result<Vec<crate::graph::GraphPath>> {
        let adjacency = self.entity_adjacency()?;
        Ok(crate::graph::multi_hop_paths(
            &adjacency, seeds, max_hops, limit,
        ))
    }

    /// Highest-frequency entities in the knowledge graph (Studio UI view).
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn top_entities(&self, limit: usize) -> Result<Vec<TopEntity>> {
        let limit = limit.clamp(1, 10_000) as i64;
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT display, kind, occurrences FROM entities \
             ORDER BY occurrences DESC, key ASC \
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit], |row| {
            Ok(TopEntity {
                display: row.get(0)?,
                kind: row.get(1)?,
                occurrences: row.get(2)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Bounded co-occurrence graph for the Studio SVG view.
    ///
    /// Nodes are the highest-frequency entities. An edge means both endpoints
    /// occur in the same chunk, and `weight` counts their shared chunks. Only
    /// edges between returned nodes are included, so the payload stays small.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn entity_graph(&self, limit: usize) -> Result<EntityGraph> {
        let cap = limit.clamp(1, 100) as i64;
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT key, display, kind, occurrences FROM entities \
             ORDER BY occurrences DESC, key ASC LIMIT ?1",
        )?;
        let mut nodes = Vec::new();
        for row in stmt.query_map(params![cap], |row| {
            Ok(EntityGraphNode {
                key: row.get(0)?,
                display: row.get(1)?,
                kind: row.get(2)?,
                occurrences: row.get(3)?,
            })
        })? {
            nodes.push(row?);
        }
        drop(stmt);

        let keys: std::collections::BTreeSet<&str> =
            nodes.iter().map(|node| node.key.as_str()).collect();
        let mut stmt = conn.prepare(
            "SELECT a.key, b.key, COUNT(DISTINCT ce_a.chunk_id) AS weight \
             FROM chunk_entities ce_a \
             JOIN entities a ON a.id = ce_a.entity_id \
             JOIN chunk_entities ce_b ON ce_b.chunk_id = ce_a.chunk_id \
             JOIN entities b ON b.id = ce_b.entity_id \
             WHERE a.id < b.id \
             GROUP BY a.key, b.key \
             ORDER BY weight DESC, a.key ASC, b.key ASC \
             LIMIT ?1",
        )?;
        let mut edges = Vec::new();
        for row in stmt.query_map(params![cap.saturating_mul(3)], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
            ))
        })? {
            let (source, target, weight) = row?;
            if keys.contains(source.as_str()) && keys.contains(target.as_str()) {
                edges.push(EntityGraphEdge {
                    source,
                    target,
                    weight,
                });
            }
        }
        Ok(EntityGraph { nodes, edges })
    }

    /// All chunks of one document in sequence order (Studio UI inspector).
    /// Returns an empty list for unknown paths.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn document_chunks(&self, path: &str) -> Result<Vec<ChunkInfo>> {
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT c.id, c.seq, c.content, c.hierarchy_path, c.char_len \
             FROM chunks c \
             JOIN documents d ON d.id = c.document_id \
             WHERE d.path = ?1 \
             ORDER BY c.seq",
        )?;
        let rows = stmt.query_map(params![path], |row| {
            Ok(ChunkInfo {
                id: row.get(0)?,
                seq: row.get(1)?,
                content: row.get(2)?,
                hierarchy_path: row.get(3)?,
                char_len: row.get(4)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }
}

/// One stored embedding row captured before a re-index, copied verbatim onto
/// a healed chunk, preserving the quantization encoding without decoding it.
struct PriorEmbedding {
    model: String,
    dim: i64,
    quantization: String,
    vector: Vec<u8>,
}

/// Everything needed to heal an existing document inside one transaction.
struct HealContext {
    old_ids: Vec<i64>,
    plan: HealPlan,
    embeddings: std::collections::HashMap<i64, Vec<PriorEmbedding>>,
}

/// Captures the pre-reindex chunk fingerprints and their embeddings so
/// unchanged chunks can keep their vectors (automatic chunk healing).
fn capture_prior_state(
    tx: &rusqlite::Transaction<'_>,
    path: &str,
    collection: &str,
    chunks: &[Chunk],
) -> Result<Option<HealContext>> {
    let document_id: Option<i64> = tx
        .query_row(
            "SELECT id FROM documents WHERE path = ?1 AND collection = ?2",
            params![path, collection],
            |row| row.get(0),
        )
        .optional()?;
    let Some(document_id) = document_id else {
        return Ok(None);
    };
    let mut old_ids: Vec<i64> = Vec::new();
    let mut old_hashes: Vec<String> = Vec::new();
    {
        let mut stmt =
            tx.prepare("SELECT id, content FROM chunks WHERE document_id = ?1 ORDER BY seq")?;
        let rows = stmt.query_map(params![document_id], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
        })?;
        for row in rows {
            let (chunk_id, content) = row?;
            old_ids.push(chunk_id);
            old_hashes.push(chunk_fingerprint(&content));
        }
    }
    let new_hashes: Vec<String> = chunks
        .iter()
        .map(|chunk| chunk_fingerprint(&chunk.content))
        .collect();
    let plan = plan_healing(&old_hashes, &new_hashes);
    if !plan.has_reuse() {
        return Ok(None);
    }
    let mut embeddings: std::collections::HashMap<i64, Vec<PriorEmbedding>> =
        std::collections::HashMap::new();
    {
        let mut stmt = tx.prepare(
            "SELECT e.chunk_id, e.model, e.dim, e.quantization, e.vector \
             FROM embeddings e JOIN chunks c ON c.id = e.chunk_id \
             WHERE c.document_id = ?1",
        )?;
        let rows = stmt.query_map(params![document_id], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                PriorEmbedding {
                    model: row.get(1)?,
                    dim: row.get(2)?,
                    quantization: row.get(3)?,
                    vector: row.get(4)?,
                },
            ))
        })?;
        for row in rows {
            let (chunk_id, embedding) = row?;
            embeddings.entry(chunk_id).or_default().push(embedding);
        }
    }
    Ok(Some(HealContext {
        old_ids,
        plan,
        embeddings,
    }))
}

/// Reads the chunk-level sensitivity tag from chunk metadata; anything other
/// than an explicit `private` marker is public (fail-open for legacy data).
fn chunk_visibility(chunk: &Chunk) -> &'static str {
    match chunk
        .metadata
        .get("visibility")
        .and_then(|value| value.as_str())
    {
        Some("private") => "private",
        Some("public") => "public",
        _ => "public",
    }
}

/// Everything [`Storage::add_document_in_collection`] hands to
/// [`ingest_document`].
struct IngestRequest<'a> {
    path: &'a str,
    collection: &'a str,
    kind: DocKind,
    text: &'a str,
    hash: &'a str,
    chunks: &'a [Chunk],
    healing: Option<&'a HealContext>,
}

/// Ingests a document inside an open transaction (helper of
/// [`Storage::add_document`]).
fn ingest_document(
    tx: &rusqlite::Transaction<'_>,
    request: IngestRequest<'_>,
) -> Result<UpsertOutcome> {
    let IngestRequest {
        path,
        collection,
        kind,
        text,
        hash,
        chunks,
        healing,
    } = request;
    let existing: Option<i64> = tx
        .query_row(
            "SELECT id FROM documents WHERE blake3_hash = ?1",
            params![hash],
            |row| row.get(0),
        )
        .optional()?;
    if let Some(id) = existing {
        let document = document_info(tx, id)?;
        return Ok(UpsertOutcome {
            document,
            deduplicated: true,
            reindexed: false,
        });
    }
    let reindexed = tx.execute(
        "DELETE FROM documents WHERE path = ?1 AND collection = ?2",
        params![path, collection],
    )? > 0;
    let now = unix_now();
    tx.execute(
        "INSERT INTO documents (path, kind, blake3_hash, byte_len, chunk_count, created_at, updated_at, collection) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![
            path,
            kind.as_str(),
            hash,
            text.len() as i64,
            chunks.len() as i64,
            now,
            now,
            collection
        ],
    )?;
    let document_id = tx.last_insert_rowid();
    let mut chunk_ids = Vec::with_capacity(chunks.len());
    {
        let mut stmt = tx.prepare(
            "INSERT INTO chunks (document_id, seq, content, char_len, token_estimate, hierarchy_path, heading_level, metadata, visibility, page_number, line_start, line_end) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        )?;
        for (index, chunk) in chunks.iter().enumerate() {
            if chunk.content.trim().is_empty() {
                return Err(StorageError::InvalidChunk {
                    index,
                    reason: "chunk content must not be empty or whitespace".into(),
                }
                .into());
            }
            stmt.execute(params![
                document_id,
                index as i64,
                chunk.content,
                chunk.char_len as i64,
                chunk.token_estimate as i64,
                chunk.hierarchy_path.join(" / "),
                chunk.heading_level.map(i64::from),
                chunk.metadata.to_string(),
                chunk_visibility(chunk),
                crate::citation::ChunkLocation::from_metadata(&chunk.metadata)
                    .page_number
                    .map(|page| page as i64),
                crate::citation::ChunkLocation::from_metadata(&chunk.metadata)
                    .line_start
                    .map(|line| line as i64),
                crate::citation::ChunkLocation::from_metadata(&chunk.metadata)
                    .line_end
                    .map(|line| line as i64),
            ])?;
            chunk_ids.push(tx.last_insert_rowid());
        }
    }
    let mut healed = 0usize;
    if let Some(context) = healing {
        let mut restore = tx.prepare(
            "INSERT OR REPLACE INTO embeddings (chunk_id, model, dim, quantization, vector) \
             VALUES (?1, ?2, ?3, ?4, ?5)",
        )?;
        for (index, reuse) in context.plan.reuse.iter().enumerate() {
            if !*reuse {
                continue;
            }
            let Some(Some(old_position)) = context.plan.old_index.get(index) else {
                continue;
            };
            let Some(old_id) = context.old_ids.get(*old_position) else {
                continue;
            };
            let Some(new_id) = chunk_ids.get(index) else {
                continue;
            };
            let Some(rows) = context.embeddings.get(old_id) else {
                continue;
            };
            for row in rows {
                restore.execute(params![
                    new_id,
                    row.model,
                    row.dim,
                    row.quantization,
                    row.vector
                ])?;
                healed += 1;
            }
        }
    }
    let entity_count = attach_entities(tx, &chunk_ids, chunks)?;
    debug!(
        entities = entity_count,
        healed, "knowledge graph edges linked"
    );
    let document = document_info(tx, document_id)?;
    Ok(UpsertOutcome {
        document,
        deduplicated: false,
        reindexed,
    })
}

/// Extracts entities per chunk and links them, inside the ingestion
/// transaction.
fn attach_entities(
    tx: &rusqlite::Transaction<'_>,
    chunk_ids: &[i64],
    chunks: &[Chunk],
) -> Result<usize> {
    let mut linked = 0usize;
    for (chunk_id, chunk) in chunk_ids.iter().zip(chunks.iter()) {
        for hit in graph::extract_entities(&chunk.content) {
            let entity_id: i64 = tx.query_row(
                "INSERT INTO entities (key, display, kind, occurrences) \
                 VALUES (?1, ?2, ?3, 1) \
                 ON CONFLICT(key) DO UPDATE SET occurrences = occurrences + 1 \
                 RETURNING id",
                params![hit.key, hit.display, hit.kind.as_str()],
                |row| row.get(0),
            )?;
            tx.execute(
                "INSERT OR IGNORE INTO chunk_entities (chunk_id, entity_id) VALUES (?1, ?2)",
                params![chunk_id, entity_id],
            )?;
            linked += 1;
        }
    }
    Ok(linked)
}

fn document_info(conn: &Connection, id: i64) -> Result<DocumentInfo> {
    conn.query_row(
        "SELECT id, path, kind, blake3_hash, byte_len, chunk_count FROM documents WHERE id = ?1",
        params![id],
        |row| {
            Ok(DocumentInfo {
                id: row.get(0)?,
                path: row.get(1)?,
                kind: row.get(2)?,
                blake3_hash: row.get(3)?,
                byte_len: row.get(4)?,
                chunk_count: row.get(5)?,
            })
        },
    )
    .optional()?
    .ok_or_else(|| StorageError::DocumentNotFound(format!("id {id}")).into())
}

fn map_lexical_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<SearchHit> {
    let metadata: serde_json::Value =
        serde_json::from_str(&row.get::<_, String>(7)?).unwrap_or_else(|_| serde_json::json!({}));
    let location = crate::citation::ChunkLocation::from_metadata(&metadata);
    Ok(SearchHit {
        chunk_id: row.get(0)?,
        document_id: row.get(1)?,
        document_path: row.get(2)?,
        collection: row.get(3)?,
        seq: row.get(4)?,
        content: row.get(5)?,
        hierarchy_path: row.get(6)?,
        metadata,
        score: row.get::<_, f64>(8)? as f32,
        source: SearchSource::Lexical,
        page_number: location.page_number,
        line_start: location.line_start,
        line_end: location.line_end,
    })
}

/// Applies document-path, collection and metadata filtering uniformly to a
/// candidate list. Missing filter fields leave hits untouched.
fn post_filter(hits: &mut Vec<SearchHit>, filter: Option<&SearchFilter>) {
    let Some(filter) = filter else {
        return;
    };
    if let Some(wanted) = &filter.document_path {
        hits.retain(|hit| hit.document_path == *wanted);
    }
    if let Some(wanted) = &filter.collection {
        hits.retain(|hit| hit.collection == *wanted);
    }
    if let Some(predicate) = &filter.metadata {
        hits.retain(|hit| predicate.matches(&hit.metadata));
    }
}

/// Whether an SQLite failure is a transient lock/IO race worth retrying.
///
/// `rusqlite` maps SQLite disk I/O errors (including the `-wal`/`-shm` scan
/// lock reported as 1546 on Windows) to `ErrorCode::SystemIoFailure`; busy
/// and locked errors share the same short retry window.
fn is_transient_open_error(error: &rusqlite::Error) -> bool {
    matches!(
        error,
        rusqlite::Error::SqliteFailure(sqlite_error, _)
            if matches!(
                sqlite_error.code,
                rusqlite::ErrorCode::SystemIoFailure
                    | rusqlite::ErrorCode::DatabaseBusy
                    | rusqlite::ErrorCode::DatabaseLocked
            )
    )
}

/// Pauses for the current attempt when `error` is transient and retries remain.
fn retry_transient_open_error(
    error: &rusqlite::Error,
    attempt: usize,
    stage: &'static str,
) -> bool {
    if attempt + 1 >= OPEN_RETRY_ATTEMPTS || !is_transient_open_error(error) {
        return false;
    }
    debug!(attempt = attempt + 1, stage, error = %error, "retrying transient SQLite bundle open failure");
    std::thread::sleep(Duration::from_millis(OPEN_RETRY_DELAYS_MS[attempt]));
    true
}

/// Opens and configures a file-backed connection with bounded lock retries.
///
/// The whole open/pragma sequence is retried so a half-configured connection
/// cannot escape into normal use after a transient sidecar-file lock.
fn open_with_retry(path: &Path) -> Result<Connection> {
    for attempt in 0..OPEN_RETRY_ATTEMPTS {
        let conn = match Connection::open(path) {
            Ok(conn) => conn,
            Err(error) => {
                if retry_transient_open_error(&error, attempt, "open") {
                    continue;
                }
                return Err(error.into());
            }
        };
        match configure(&conn) {
            Ok(()) => return Ok(conn),
            Err(KivaraError::Storage(StorageError::Sql(error))) => {
                if retry_transient_open_error(&error, attempt, "pragma") {
                    continue;
                }
                return Err(error.into());
            }
            Err(error) => return Err(error),
        }
    }
    unreachable!("the retry loop returns on its final attempt")
}

/// Applies the WAL/NORMAL/foreign-keys connection settings.
///
/// Called for every `Storage` handle, file-backed or in-memory. The busy
/// handler is installed **first** because even `PRAGMA journal_mode=WAL` can
/// contend with a peer process that is mid-transaction. The settings are read
/// back and verified: silently falling back to `DELETE` journalling would
/// reintroduce `SQLITE_BUSY` and reader/writer blocking in production.
fn configure(conn: &Connection) -> Result<()> {
    conn.busy_timeout(BUSY_TIMEOUT)?;
    // Re-issuing `journal_mode=WAL` on an already-WAL database makes SQLite
    // re-initialize the shared `-shm` file. On Windows that can transiently
    // turn a concurrent writer's connection read-only (SQLITE_READONLY), so
    // only the first opener performs the switch.
    let mut journal: String = conn.query_row("PRAGMA journal_mode", [], |row| row.get(0))?;
    if journal != "wal" && journal != "memory" {
        conn.execute_batch("PRAGMA journal_mode=WAL;")?;
        journal = conn.query_row("PRAGMA journal_mode", [], |row| row.get(0))?;
    }
    // `synchronous` and `foreign_keys` are connection-local and safe to apply
    // on every handle. `execute_batch` also handles statements with no rows.
    conn.execute_batch("PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;")?;
    let synchronous: i64 = conn.query_row("PRAGMA synchronous", [], |row| row.get(0))?;
    // In-memory stores have no WAL file and legitimately report `memory`.
    if journal != "wal" && journal != "memory" {
        return Err(StorageError::InvalidBundleState(format!(
            "SQLite journal mode is {journal}; WAL is required for concurrent access"
        ))
        .into());
    }
    // NORMAL == 1. FULL (2) would fsync on every commit; OFF (0) risks a
    // corrupted file after a power loss.
    if synchronous != 1 {
        return Err(StorageError::InvalidBundleState(format!(
            "SQLite synchronous mode is {synchronous}; NORMAL (1) is required"
        ))
        .into());
    }
    debug!(journal_mode = %journal, synchronous, busy_timeout_ms = BUSY_TIMEOUT.as_millis() as u64,
           "sqlite pragmas configured");
    Ok(())
}

/// BLAKE3 hex hash of document content, used as the deduplication key.
#[must_use]
pub fn content_hash(text: &str) -> String {
    blake3::hash(text.as_bytes()).to_hex().to_string()
}

/// Encodes a vector as concatenated little-endian `f32` bytes.
#[must_use]
pub fn encode_f32(vector: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vector.len() * 4);
    for value in vector {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// Decodes a little-endian `f32` blob produced by [`encode_f32`].
///
/// # Errors
/// Fails when the blob length is not a multiple of 4.
pub fn decode_f32(blob: &[u8]) -> Result<Vec<f32>> {
    if !blob.len().is_multiple_of(4) {
        return Err(StorageError::InvalidEmbedding(format!(
            "vector blob length {} is not a multiple of 4",
            blob.len()
        ))
        .into());
    }
    Ok(blob
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect())
}

/// Wall-clock seconds since the Unix epoch for bundle timestamps; returns 0
/// when the system clock predates the epoch so metadata stays representable.
pub(crate) fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs() as i64)
}

/// Builds a compact provenance label from a document path and metadata.
fn provenance_label(path: &str, metadata: &serde_json::Value) -> String {
    let lowered = path.trim().to_ascii_lowercase();
    if let Some(rest) = lowered
        .strip_prefix("https://")
        .or_else(|| lowered.strip_prefix("http://"))
    {
        let host = rest
            .split('/')
            .next()
            .unwrap_or("unknown")
            .split('@')
            .next_back()
            .unwrap_or("unknown");
        return format!("web:{host}");
    }
    if lowered.starts_with("import://") {
        let source = metadata
            .get("source")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("import");
        return format!("import:{source}");
    }
    if lowered.contains("://") {
        return "external".to_string();
    }
    format!("local:{path}")
}

/// SQL fragment restricting embeddings to a collection (empty for "all").
fn collection_clause(collection: Option<&str>) -> &'static str {
    match collection {
        Some(_) => " AND d.collection = ?2",
        None => "",
    }
}

/// Bind list for the `?1 = model` / optional `?2 = collection` SQL fragments
/// built with [`collection_clause`]. The clause adds a second placeholder
/// only when a collection is scoped, so the parameter count must be dynamic;
/// a fixed `params![model]` is wrong for scoped vector searches.
fn model_collection_params(model: &str, collection: Option<&str>) -> Vec<rusqlite::types::Value> {
    let mut binds = Vec::with_capacity(2);
    binds.push(rusqlite::types::Value::Text(model.to_string()));
    if let Some(name) = collection {
        binds.push(rusqlite::types::Value::Text(name.to_string()));
    }
    binds
}

/// Jaccard similarity over whitespace-normalized alphanumeric tokens.
fn jaccard_similarity(a: &str, b: &str) -> f32 {
    fn tokens(text: &str) -> std::collections::HashSet<String> {
        text.split(|ch: char| !ch.is_alphanumeric())
            .filter(|token| token.chars().count() >= 2)
            .map(str::to_lowercase)
            .collect()
    }
    let a = tokens(a);
    let b = tokens(b);
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let intersection = a.intersection(&b).count() as f32;
    let union = a.len() + b.len() - a.intersection(&b).count();
    if union == 0 {
        return 0.0;
    }
    intersection / union as f32
}

/// Primary key used for a collection's persisted HNSW blob (`""` = all).
fn index_key(collection: Option<&str>) -> &str {
    collection.unwrap_or("")
}

/// Inverse of [`index_key`]: an empty collection string means "all".
fn collection_opt(collection: &str) -> Option<&str> {
    if collection.is_empty() {
        None
    } else {
        Some(collection)
    }
}

/// Decodes a stored vector blob of either encoding into `f32` space.
pub(crate) fn decode_embedding(blob: &[u8], quantization: &str) -> Result<Vec<f32>> {
    match quantization {
        "i8" => Ok(crate::quantize::dequantize(
            &crate::quantize::decode_quantized(blob)?,
        )),
        "bin1" => {
            let (dim, words) = crate::quantize::decode_binary(blob)?;
            Ok(crate::quantize::dequantize_binary(dim, &words))
        }
        _ => decode_f32(blob),
    }
}

/// Turns raw user input into a safe FTS5 MATCH expression: quoted, OR-joined,
/// lowercased alphanumeric terms (FTS5's `unicode61` tokenizer equivalent).
fn sanitize_fts_query(query: &str) -> String {
    fn push_word(word: &str, out: &mut String) {
        if word.is_empty() {
            return;
        }
        if !out.is_empty() {
            out.push_str(" OR ");
        }
        out.push('"');
        out.push_str(word);
        out.push('"');
    }

    let mut out = String::new();
    let mut word = String::new();
    for ch in query.chars() {
        if ch.is_alphanumeric() {
            for lowered in ch.to_lowercase() {
                word.push(lowered);
            }
        } else {
            push_word(&word, &mut out);
            word.clear();
        }
    }
    push_word(&word, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunker::DocKind;
    use crate::error::KivaraError;

    fn expect_ok<T, E: std::fmt::Debug>(result: std::result::Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(err) => panic!("expected success, got: {err:?}"),
        }
    }

    fn expect_err<T, E: std::fmt::Debug>(result: std::result::Result<T, E>) -> E {
        match result {
            Ok(_) => panic!("expected error, got success"),
            Err(err) => err,
        }
    }

    fn chunk(content: &str) -> Chunk {
        Chunk {
            seq: 0,
            content: content.to_owned(),
            hierarchy_path: vec!["root".to_string()],
            heading_level: None,
            char_len: content.chars().count(),
            token_estimate: (content.chars().count() / 4).max(1),
            metadata: serde_json::json!({ "kind": "text" }),
        }
    }

    #[test]
    fn configure_enforces_wal_normal_and_five_second_busy_timeout() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("pragmas.kiv");
        let conn = expect_ok(Connection::open(&path));
        expect_ok(configure(&conn));
        let busy: i64 = expect_ok(conn.query_row("PRAGMA busy_timeout", [], |row| row.get(0)));
        let journal: String =
            expect_ok(conn.query_row("PRAGMA journal_mode", [], |row| row.get(0)));
        let synchronous: i64 =
            expect_ok(conn.query_row("PRAGMA synchronous", [], |row| row.get(0)));
        assert!(
            busy >= 5000,
            "busy_timeout must be at least 5000 ms, got {busy}"
        );
        assert_eq!(journal, "wal");
        assert_eq!(synchronous, 1, "synchronous must be NORMAL");
        let foreign_keys: i64 =
            expect_ok(conn.query_row("PRAGMA foreign_keys", [], |row| row.get(0)));
        assert_eq!(foreign_keys, 1);
    }

    #[test]
    fn configure_accepts_in_memory_journal_mode() {
        let conn = expect_ok(Connection::open_in_memory());
        expect_ok(configure(&conn));
        let busy: i64 = expect_ok(conn.query_row("PRAGMA busy_timeout", [], |row| row.get(0)));
        let journal: String =
            expect_ok(conn.query_row("PRAGMA journal_mode", [], |row| row.get(0)));
        assert!(busy >= 5000);
        assert_eq!(journal, "memory");
    }

    #[test]
    fn open_succeeds_across_rapid_reopen_cycles() {
        let dir = expect_ok(tempfile::tempdir());
        let path = dir.path().join("rapid-reopen.kiv");

        for cycle in 0..OPEN_RETRY_ATTEMPTS {
            let storage = expect_ok(Storage::open(&path));
            assert_eq!(
                expect_ok(storage.stats()).schema_version,
                SCHEMA_VERSION,
                "cycle {cycle} left the bundle in an unusable state"
            );
        }

        let storage = expect_ok(Storage::open(&path));
        assert_eq!(expect_ok(storage.stats()).schema_version, SCHEMA_VERSION);
    }

    #[test]
    fn schema_initializes_and_reports_zero_stats() {
        let storage = expect_ok(Storage::open_in_memory());
        let stats = expect_ok(storage.stats());
        assert_eq!(stats.documents, 0);
        assert_eq!(stats.chunks, 0);
        assert_eq!(stats.embeddings, 0);
        assert_eq!(stats.entities, 0);
        assert_eq!(stats.schema_version, SCHEMA_VERSION);
        assert_eq!(stats.file_bytes, None);
    }

    #[test]
    fn v1_schema_is_migrated_to_v5() {
        let dir = expect_ok(tempfile::tempdir());
        let db_path = dir.path().join("v1.kiv");
        {
            let raw = expect_ok(Connection::open(&db_path));
            expect_ok(raw.execute_batch(
                "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                 CREATE TABLE documents (id INTEGER PRIMARY KEY, path TEXT, kind TEXT, blake3_hash TEXT, byte_len INTEGER, chunk_count INTEGER, created_at INTEGER, updated_at INTEGER);
                 CREATE TABLE chunks (id INTEGER PRIMARY KEY, document_id INTEGER, seq INTEGER, content TEXT, char_len INTEGER, token_estimate INTEGER, hierarchy_path TEXT, heading_level INTEGER, metadata TEXT);
                 INSERT INTO meta VALUES ('schema_version', '1');",
            ));
        }
        let storage = expect_ok(Storage::open(&db_path));
        let stats = expect_ok(storage.stats());
        assert_eq!(stats.schema_version, SCHEMA_VERSION);
        // All migrated-in features are usable after the migration.
        expect_ok(storage.add_document(
            "doc.md",
            DocKind::Text,
            "text",
            &[chunk("Kivara Corp rules")],
        ));
        let stats = expect_ok(storage.stats());
        assert!(stats.entities >= 1);
        // Collections work on the migrated file.
        expect_ok(storage.add_document_in_collection(
            "new.md",
            "tenant-new",
            DocKind::Text,
            "new",
            &[chunk("fresh content for tenant new")],
        ));
        let collections = expect_ok(storage.collections());
        assert_eq!(
            collections,
            vec!["default".to_string(), "tenant-new".to_string()]
        );
    }

    #[test]
    fn v2_schema_is_migrated_to_v5() {
        let dir = expect_ok(tempfile::tempdir());
        let db_path = dir.path().join("v2.kiv");
        {
            // Fresh v2 file: create with the current build, then downgrade the
            // recorded version to simulate an older client.
            let storage = expect_ok(Storage::open(&db_path));
            expect_ok(storage.add_document(
                "doc.md",
                DocKind::Text,
                "text",
                &[chunk("legacy content")],
            ));
            drop(storage);
            let raw = expect_ok(Connection::open(&db_path));
            expect_ok(raw.execute(
                "UPDATE meta SET value = '2' WHERE key = 'schema_version'",
                [],
            ));
        }
        let storage = expect_ok(Storage::open(&db_path));
        let stats = expect_ok(storage.stats());
        assert_eq!(stats.schema_version, SCHEMA_VERSION);
        assert!(!expect_ok(storage.search_lexical("legacy content", 5, None)).is_empty());
        expect_ok(storage.check_fts_integrity());
    }

    #[test]
    fn identical_content_is_deduplicated() {
        let storage = expect_ok(Storage::open_in_memory());
        let text = "the same content";
        let chunks = [chunk("the same content chunk")];

        let first = expect_ok(storage.add_document("a.md", DocKind::Text, text, &chunks));
        assert!(!first.deduplicated);
        assert_eq!(first.document.chunk_count, 1);

        let second = expect_ok(storage.add_document("b.md", DocKind::Text, text, &chunks));
        assert!(second.deduplicated);
        assert_eq!(second.document.id, first.document.id);

        let same_path = expect_ok(storage.add_document("a.md", DocKind::Text, text, &chunks));
        assert!(same_path.deduplicated);

        let stats = expect_ok(storage.stats());
        assert_eq!(stats.documents, 1);
        assert_eq!(stats.chunks, 1);
    }

    #[test]
    fn changed_content_reindexes_same_path() {
        let storage = expect_ok(Storage::open_in_memory());
        let v1 = [chunk("first version mentions obelisk1")];
        let v2 = [
            chunk("first part of obelisk2"),
            chunk("second part of obelisk2"),
        ];

        expect_ok(storage.add_document("doc.md", DocKind::Text, "first version", &v1));
        let outcome =
            expect_ok(storage.add_document("doc.md", DocKind::Text, "second version", &v2));
        assert!(outcome.reindexed);
        assert!(!outcome.deduplicated);
        assert_eq!(outcome.document.chunk_count, 2);

        assert!(expect_ok(storage.search_lexical("obelisk1", 10, None)).is_empty());
        let hits = expect_ok(storage.search_lexical("obelisk2", 10, None));
        assert_eq!(hits.len(), 2);
        let stats = expect_ok(storage.stats());
        assert_eq!(stats.chunks, 2);
    }

    #[test]
    fn bm25_returns_relevant_documents_ranked() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "rust.md",
            DocKind::Text,
            "rust systems",
            &[chunk(
                "Rust is a systems programming language focused on safety and speed.",
            )],
        ));
        expect_ok(storage.add_document(
            "python.md",
            DocKind::Text,
            "python scripting",
            &[chunk(
                "Python is a high level scripting language with dynamic types.",
            )],
        ));
        expect_ok(storage.add_document(
            "compare.md",
            DocKind::Text,
            "rust vs python",
            &[chunk(
                "Comparing Rust and Python for backend services in production.",
            )],
        ));

        let hits = expect_ok(storage.search_lexical("rust python", 10, None));
        assert_eq!(hits.len(), 3, "all documents mention at least one term");
        assert_eq!(
            hits[0].document_path, "compare.md",
            "doc matching both terms ranks first"
        );
        assert_eq!(hits[0].source, SearchSource::Lexical);
        assert!(hits[0].score > 0.0);

        let only_rust = expect_ok(storage.search_lexical("rust", 10, None));
        assert_eq!(only_rust.len(), 2);
        assert!(only_rust.iter().all(|hit| hit.document_path != "python.md"));

        let limited = expect_ok(storage.search_lexical("rust", 1, None));
        assert_eq!(limited.len(), 1);
    }

    #[test]
    fn punctuation_heavy_query_is_sanitized() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "cpp.md",
            DocKind::Text,
            "c plus plus",
            &[chunk("The C++ programming language compiles fast.")],
        ));
        let hits = expect_ok(storage.search_lexical("C++!!!", 10, None));
        assert_eq!(hits.len(), 1);
        assert!(hits[0].content.contains("C++"));
        assert!(expect_ok(storage.search_lexical("!!! ???", 10, None)).is_empty());
    }

    #[test]
    fn lexical_document_filter_restricts_results() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document("a.md", DocKind::Text, "a", &[chunk("shared term alpha")]));
        expect_ok(storage.add_document("b.md", DocKind::Text, "b", &[chunk("shared term beta")]));
        let filter = SearchFilter {
            document_path: Some("b.md".into()),
            collection: None,
            metadata: None,
            embedding_model: None,
            metric: None,
        };
        let hits = expect_ok(storage.search_lexical("shared term", 10, Some(&filter)));
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].document_path, "b.md");
    }

    #[test]
    fn invalid_chunk_rolls_back_entire_ingestion() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "good.md",
            DocKind::Text,
            "good doc",
            &[chunk("good content")],
        ));
        let stats_before = expect_ok(storage.stats());

        let bad_chunks = [chunk("valid first"), chunk("   ")];
        let err = expect_err(storage.add_document("bad.md", DocKind::Text, "bad doc", &bad_chunks));
        assert!(
            matches!(
                err,
                KivaraError::Storage(StorageError::InvalidChunk { index: 1, .. })
            ),
            "unexpected error: {err:?}"
        );

        let stats_after = expect_ok(storage.stats());
        assert_eq!(stats_before.documents, stats_after.documents);
        assert_eq!(stats_before.chunks, stats_after.chunks);
        assert!(expect_ok(storage.search_lexical("bad doc", 10, None)).is_empty());
        assert!(
            expect_ok(storage.search_lexical("valid first", 10, None)).is_empty(),
            "the rolled-back document's chunks must not be searchable"
        );
        assert_eq!(
            expect_ok(storage.search_lexical("good content", 10, None)).len(),
            1
        );
    }

    #[test]
    fn empty_path_is_rejected() {
        let storage = expect_ok(Storage::open_in_memory());
        let err = expect_err(storage.add_document("  ", DocKind::Text, "text", &[chunk("c")]));
        assert!(matches!(
            err,
            KivaraError::Storage(StorageError::InvalidPath(_))
        ));
    }

    #[test]
    fn embeddings_roundtrip_and_power_vector_search() {
        let storage = expect_ok(Storage::open_in_memory());
        let outcome = expect_ok(storage.add_document(
            "vec.md",
            DocKind::Text,
            "vector doc",
            &[chunk("cats purr loudly"), chunk("dogs bark loudly")],
        ));
        // Chunk ids are dense rowids; fetch them via the missing-embeddings
        // work list to avoid assuming the id layout.
        let missing = expect_ok(storage.missing_embedding_chunk_ids("m1", 10));
        assert_eq!(missing.len(), 2);
        let cat_chunk = missing[0].0; // seq 0: "cats purr loudly"
        let dog_chunk = missing[1].0;
        expect_ok(storage.set_embedding(cat_chunk, "m1", &[1.0, 0.0, 0.0, 0.0]));
        expect_ok(storage.set_embedding(dog_chunk, "m1", &[0.0, 1.0, 0.0, 0.0]));
        drop(outcome);

        let stored = expect_ok(storage.embedding(cat_chunk));
        assert_eq!(stored.as_ref().map(|(model, _)| model.as_str()), Some("m1"));
        assert_eq!(
            stored.map(|(_, vector)| vector),
            Some(vec![1.0, 0.0, 0.0, 0.0])
        );

        // Without a model filter: brute-force scan over all models.
        let hits = expect_ok(storage.search_vector(&[0.9, 0.1, 0.0, 0.0], 2, None));
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].chunk_id, cat_chunk);
        assert_eq!(hits[0].source, SearchSource::Vector);
        assert!(hits[0].score > 0.9);

        // With a model filter: HNSW-indexed path (rebuilt on demand here).
        let filter = SearchFilter {
            document_path: None,
            collection: None,
            metadata: None,
            embedding_model: Some("m1".into()),
            metric: None,
        };
        let indexed = expect_ok(storage.search_vector(&[0.9, 0.1, 0.0, 0.0], 2, Some(&filter)));
        assert_eq!(indexed[0].chunk_id, cat_chunk);
        assert!(indexed[0].score > 0.9);

        let wrong_model = SearchFilter {
            document_path: None,
            collection: None,
            metadata: None,
            embedding_model: Some("other-model".into()),
            metric: None,
        };
        assert!(
            expect_ok(storage.search_vector(&[1.0, 0.0, 0.0, 0.0], 2, Some(&wrong_model)))
                .is_empty()
        );

        let wrong_dim = expect_ok(storage.search_vector(&[1.0, 0.0], 2, None));
        assert!(wrong_dim.is_empty(), "mismatched dimensions are skipped");

        assert!(storage.search_vector(&[], 2, None).is_err());
        assert!(
            storage
                .search_vector(&[f32::NAN, 0.0, 0.0, 0.0], 2, None)
                .is_err()
        );
        assert!(storage.set_embedding(99_999, "m1", &[1.0]).is_err());
        assert!(storage.set_embedding(cat_chunk, " ", &[1.0]).is_err());
    }

    #[test]
    fn dimension_mismatch_is_rejected_for_same_model() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "doc.md",
            DocKind::Text,
            "doc",
            &[chunk("one"), chunk("two")],
        ));
        let missing = expect_ok(storage.missing_embedding_chunk_ids("m1", 10));
        let first = missing[0].0;
        let second = missing[1].0;
        expect_ok(storage.set_embedding(first, "m1", &[1.0, 0.0, 0.0, 0.0]));
        let err = expect_err(storage.set_embedding(second, "m1", &[1.0, 0.0]));
        assert!(matches!(
            err,
            KivaraError::Storage(StorageError::InvalidEmbedding(_))
        ));
        // A different model may use its own dimensionality.
        expect_ok(storage.set_embedding(second, "m2", &[1.0, 0.0]));
    }

    #[test]
    fn missing_embeddings_lists_only_unembedded_chunks() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "doc.md",
            DocKind::Text,
            "doc",
            &[chunk("one"), chunk("two"), chunk("three")],
        ));
        let missing = expect_ok(storage.missing_embedding_chunk_ids("model", 10));
        assert_eq!(missing.len(), 3);
        expect_ok(storage.set_embedding(missing[0].0, "model", &[1.0, 0.0]));
        let missing = expect_ok(storage.missing_embedding_chunk_ids("model", 10));
        assert_eq!(missing.len(), 2);
        assert_eq!(missing[0].1, "two");
    }

    #[test]
    fn reindex_cascades_embedding_deletion() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document("doc.md", DocKind::Text, "v1", &[chunk("first version")]));
        let chunk_id = expect_ok(storage.missing_embedding_chunk_ids("m", 10))[0].0;
        expect_ok(storage.set_embedding(chunk_id, "m", &[1.0, 1.0]));
        assert_eq!(expect_ok(storage.stats()).embeddings, 1);

        expect_ok(storage.add_document("doc.md", DocKind::Text, "v2", &[chunk("second version")]));
        let stats = expect_ok(storage.stats());
        assert_eq!(
            stats.embeddings, 0,
            "old chunks (and their embeddings) must be gone"
        );
        assert_eq!(stats.chunks, 1);
    }

    #[test]
    fn entities_are_extracted_and_linked() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "entities.md",
            DocKind::Text,
            "entities",
            &[
                chunk("Kivara Corp announced the release today #rustlang"),
                chunk("Kivara Corp also ships hybrid search"),
            ],
        ));
        let stats = expect_ok(storage.stats());
        assert_eq!(stats.entities, 2, "expected 'kivara corp' + 'tag:rustlang'");
        // Deleting the document removes its graph edges AND prunes the now
        // orphaned entity rows (graph integrity).
        assert!(expect_ok(storage.delete_document("entities.md")));
        let stats = expect_ok(storage.stats());
        assert_eq!(stats.entities, 0, "orphaned entities must be pruned");
    }

    #[test]
    fn graph_boost_surfaces_related_chunks() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "kivara.md",
            DocKind::Text,
            "kivara",
            &[
                chunk("Kivara Corp released the engine today"),
                chunk("Zebra quartz news from Kivara Corp"),
                chunk("Completely unrelated lemur banana words"),
            ],
        ));
        expect_ok(storage.add_document(
            "other.md",
            DocKind::Text,
            "other",
            &[chunk("Zebra quartz facts about minerals and gems")],
        ));
        let all = expect_ok(storage.missing_embedding_chunk_ids("probe", 10));
        let sibling_id = all
            .iter()
            .find(|(_, content)| content.contains("released the engine"))
            .map(|(id, _)| *id)
            .unwrap_or_else(|| panic!("sibling chunk must exist"));

        // Without boost: only the two chunks actually containing query terms.
        let plain =
            expect_ok(storage.search_hybrid_with_boost("zebra quartz", None, 5, None, false));
        assert_eq!(plain.len(), 2);
        assert!(plain.iter().all(|hit| hit.chunk_id != sibling_id));

        // With boost: the sibling chunk sharing the "kivara corp" entity joins.
        let boosted =
            expect_ok(storage.search_hybrid_with_boost("zebra quartz", None, 5, None, true));
        assert!(boosted.len() >= 3);
        let graph_hit = boosted.iter().find(|hit| hit.chunk_id == sibling_id);
        assert!(
            graph_hit.is_some(),
            "entity sibling must be boosted: {boosted:?}"
        );
        assert_eq!(
            graph_hit.expect("checked above").source,
            SearchSource::Graph
        );
    }

    #[test]
    fn vector_index_persists_and_survives_reopen() {
        let dir = expect_ok(tempfile::tempdir());
        let db_path = dir.path().join("indexed.kiv");
        {
            let storage = expect_ok(Storage::open(&db_path));
            expect_ok(storage.add_document(
                "vec.md",
                DocKind::Text,
                "vec",
                &[chunk("cats purr loudly"), chunk("dogs bark loudly")],
            ));
            let missing = expect_ok(storage.missing_embedding_chunk_ids("m1", 10));
            expect_ok(storage.set_embedding(missing[0].0, "m1", &[1.0, 0.0, 0.0, 0.0]));
            expect_ok(storage.set_embedding(missing[1].0, "m1", &[0.0, 1.0, 0.0, 0.0]));
            let persisted = expect_ok(storage.persist_vector_index("m1"));
            assert_eq!(persisted, 2);
            let info = expect_ok(storage.vector_index_info("m1"));
            assert_eq!(info.map(|info| info.chunk_count), Some(2));
        }
        // Fresh handle: the graph must load from the blob, not rebuild.
        let storage = expect_ok(Storage::open(&db_path));
        let info = expect_ok(storage.vector_index_info("m1"));
        assert!(info.is_some());
        let filter = SearchFilter {
            document_path: None,
            collection: None,
            metadata: None,
            embedding_model: Some("m1".into()),
            metric: None,
        };
        let hits = expect_ok(storage.search_vector(&[0.9, 0.1, 0.0, 0.0], 2, Some(&filter)));
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].chunk_id, missing_of(&storage, 0));
        expect_ok(storage.check_fts_integrity());
    }

    fn missing_of(storage: &Storage, index: usize) -> i64 {
        let missing = expect_ok(storage.missing_embedding_chunk_ids("probe", 10));
        missing[index].0
    }

    #[test]
    fn vector_index_rebuilds_when_dirty() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "vec.md",
            DocKind::Text,
            "vec",
            &[chunk("cats purr loudly"), chunk("dogs bark loudly")],
        ));
        let missing = expect_ok(storage.missing_embedding_chunk_ids("m1", 10));
        expect_ok(storage.set_embedding(missing[0].0, "m1", &[1.0, 0.0, 0.0, 0.0]));
        expect_ok(storage.set_embedding(missing[1].0, "m1", &[0.0, 1.0, 0.0, 0.0]));
        expect_ok(storage.persist_vector_index("m1"));

        // A new document + embedding invalidates the cached graph and makes
        // the persisted blob stale (count drift), so the next search rebuilds.
        expect_ok(storage.add_document(
            "vec2.md",
            DocKind::Text,
            "vec2",
            &[chunk("birds chirp loudly outside")],
        ));
        let new_missing = expect_ok(storage.missing_embedding_chunk_ids("m1", 10));
        assert_eq!(new_missing.len(), 1);
        expect_ok(storage.set_embedding(new_missing[0].0, "m1", &[0.0, 0.0, 1.0, 0.0]));

        let filter = SearchFilter {
            document_path: None,
            collection: None,
            metadata: None,
            embedding_model: Some("m1".into()),
            metric: None,
        };
        let hits = expect_ok(storage.search_vector(&[0.0, 0.0, 0.95, 0.05], 3, Some(&filter)));
        assert_eq!(
            hits[0].chunk_id, new_missing[0].0,
            "rebuild must surface the new chunk"
        );

        // Re-persisting captures the rebuilt graph.
        let persisted = expect_ok(storage.persist_vector_index("m1"));
        assert_eq!(persisted, 3);
        let info = expect_ok(storage.vector_index_info("m1"));
        assert_eq!(info.map(|info| info.chunk_count), Some(3));
    }

    #[test]
    fn fts_stays_consistent_across_mutations() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document("a.md", DocKind::Text, "a", &[chunk("alpha beta gamma")]));
        expect_ok(storage.add_document("b.md", DocKind::Text, "b", &[chunk("delta epsilon zeta")]));
        assert!(expect_ok(storage.delete_document("a.md")));
        expect_ok(storage.check_fts_integrity());
        assert!(expect_ok(storage.search_lexical("alpha", 10, None)).is_empty());
        assert_eq!(
            expect_ok(storage.search_lexical("delta", 10, None)).len(),
            1
        );
        assert!(!expect_ok(storage.delete_document("a.md")));
    }

    #[test]
    fn wal_file_persists_across_reopen() {
        let dir = expect_ok(tempfile::tempdir());
        let db_path = dir.path().join("test.kiv");
        {
            let storage = expect_ok(Storage::open(&db_path));
            expect_ok(storage.add_document(
                "doc.md",
                DocKind::Text,
                "persisted",
                &[chunk("durable unique marker xyzzy")],
            ));
        }
        let storage = expect_ok(Storage::open(&db_path));
        let stats = expect_ok(storage.stats());
        assert_eq!(stats.documents, 1);
        assert_eq!(stats.chunks, 1);
        assert!(stats.file_bytes.is_some_and(|bytes| bytes > 0));
        let hits = expect_ok(storage.search_lexical("xyzzy", 10, None));
        assert_eq!(hits.len(), 1);
        expect_ok(storage.check_fts_integrity());
        assert_eq!(expect_ok(storage.list_documents())[0].path, "doc.md");
    }

    #[test]
    fn unsupported_schema_version_is_rejected() {
        let dir = expect_ok(tempfile::tempdir());
        let db_path = dir.path().join("test.kiv");
        drop(expect_ok(Storage::open(&db_path)));
        {
            let raw = expect_ok(Connection::open(&db_path));
            expect_ok(raw.execute(
                "UPDATE meta SET value = '999' WHERE key = 'schema_version'",
                [],
            ));
        }
        let err = expect_err(Storage::open(&db_path));
        match err {
            KivaraError::Storage(StorageError::UnsupportedSchema { found, expected }) => {
                assert_eq!(found, "999");
                assert_eq!(expected, SCHEMA_VERSION);
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn fts_query_sanitization() {
        assert_eq!(sanitize_fts_query("C++ (\"lang\")!!"), "\"c\" OR \"lang\"");
        assert_eq!(
            sanitize_fts_query("  Hello   WORLD  "),
            "\"hello\" OR \"world\""
        );
        assert_eq!(sanitize_fts_query("!!! ??? ---"), "");
        assert_eq!(sanitize_fts_query(""), "");
        assert_eq!(sanitize_fts_query("über café"), "\"über\" OR \"café\"");
    }

    #[test]
    fn f32_blob_encoding_roundtrip() {
        let vector = vec![0.0, -1.5, 3.25, f32::INFINITY];
        let blob = encode_f32(&vector);
        assert_eq!(blob.len(), 16);
        let decoded = expect_ok(decode_f32(&blob));
        assert_eq!(decoded, vector);
        assert!(decode_f32(&[1, 2, 3]).is_err());
    }

    #[test]
    fn quantized_store_roundtrips_and_shrinks_blobs() {
        let dim = 384;
        let storage = expect_ok(Storage::open_in_memory_with_options(Options {
            quantize_int8: true,
            max_hnsw_memory_bytes: None,
        }));
        expect_ok(storage.add_document(
            "vec.md",
            DocKind::Text,
            "vec",
            &[chunk("alpha beta gamma"), chunk("delta epsilon zeta")],
        ));
        let missing = expect_ok(storage.missing_embedding_chunk_ids("m1", 10));
        for (index, (chunk_id, _)) in missing.iter().enumerate() {
            let vector: Vec<f32> = (0..dim)
                .map(|d| ((d * (index + 3)) % 17) as f32 - 8.0)
                .collect();
            expect_ok(storage.set_embedding(*chunk_id, "m1", &vector));
        }
        // f32 would be 384 * 4 = 1536 bytes per row; int8 is 384 + 8 = 392.
        let blob_bytes = expect_ok(storage.embedding_blob_bytes());
        assert_eq!(
            blob_bytes,
            ((dim + 8) * 2) as i64,
            "int8 blobs must be ~75% smaller"
        );

        // Search decodes transparently and ranks correctly.
        let query: Vec<f32> = (0..dim).map(|d| ((d * 3) % 17) as f32 - 8.0).collect();
        let filter = SearchFilter {
            document_path: None,
            collection: None,
            metadata: None,
            embedding_model: Some("m1".into()),
            metric: None,
        };
        let hits = expect_ok(storage.search_vector(&query, 2, Some(&filter)));
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].chunk_id, missing[0].0, "closest vector ranks first");

        // embedding() dequantizes transparently.
        let stored = expect_ok(storage.embedding(missing[0].0));
        assert_eq!(stored.map(|(_, vector)| vector.len()), Some(dim));
    }

    #[test]
    fn mixed_f32_and_int8_rows_search_together() {
        let dir = expect_ok(tempfile::tempdir());
        let db_path = dir.path().join("mixed.kiv");
        expect_ok(storage_add_two_docs(&db_path));

        // First write lands as f32, then the store is reopened with int8.
        {
            let storage = expect_ok(Storage::open(&db_path));
            let missing = expect_ok(storage.missing_embedding_chunk_ids("m1", 10));
            expect_ok(storage.set_embedding(missing[0].0, "m1", &[1.0, 0.0, 0.0, 0.0]));
        }
        {
            let storage = expect_ok(Storage::open_with_options(
                &db_path,
                Options {
                    quantize_int8: true,
                    max_hnsw_memory_bytes: None,
                },
            ));
            let missing = expect_ok(storage.missing_embedding_chunk_ids("m1", 10));
            assert_eq!(missing.len(), 1);
            expect_ok(storage.set_embedding(missing[0].0, "m1", &[0.0, 1.0, 0.0, 0.0]));
        }
        // A fresh handle decodes both encodings in one scan.
        let storage = expect_ok(Storage::open(&db_path));
        let filter = SearchFilter {
            document_path: None,
            collection: None,
            metadata: None,
            embedding_model: Some("m1".into()),
            metric: None,
        };
        let hits = expect_ok(storage.search_vector(&[1.0, 0.0, 0.0, 0.0], 2, Some(&filter)));
        assert_eq!(hits.len(), 2, "mixed encodings must both be searchable");
        assert_eq!(hits[0].chunk_id, 1, "exact f32 match ranks first");
        // HNSW build also spans both encodings.
        let nodes = expect_ok(storage.persist_vector_index("m1"));
        assert_eq!(nodes, 2);
    }

    fn storage_add_two_docs(db_path: &Path) -> Result<Storage> {
        let storage = Storage::open(db_path)?;
        storage.add_document(
            "a.md",
            DocKind::Text,
            "a",
            &[chunk("cats purr loudly"), chunk("dogs bark loudly")],
        )?;
        Ok(storage)
    }

    #[test]
    fn top_entities_ranks_by_occurrences() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "a.md",
            DocKind::Text,
            "a",
            &[
                chunk("Kivara Corp ships fast"),
                chunk("Kivara Corp ships again"),
            ],
        ));
        expect_ok(storage.add_document(
            "b.md",
            DocKind::Text,
            "b",
            &[chunk("Kivara Corp once more #rustlang")],
        ));
        let top = expect_ok(storage.top_entities(10));
        assert_eq!(top[0].display, "Kivara Corp");
        assert_eq!(top[0].kind, "phrase");
        assert_eq!(top[0].occurrences, 3);
        assert!(top.iter().any(|entity| entity.display == "#rustlang"));

        let limited = expect_ok(storage.top_entities(1));
        assert_eq!(limited.len(), 1);
        assert!(top.len() >= 2, "both the entity and the tag must be listed");
    }

    #[test]
    fn entity_graph_reports_real_cooccurrence_edges() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "a.md",
            DocKind::Text,
            "a",
            &[
                chunk("Kivara Corp ships fast"),
                chunk("Kivara Corp ships again"),
            ],
        ));
        expect_ok(storage.add_document(
            "b.md",
            DocKind::Text,
            "b",
            &[chunk("Kivara Corp once more #rustlang")],
        ));
        let graph = expect_ok(storage.entity_graph(15));
        let key = graph
            .nodes
            .iter()
            .find(|node| node.display == "Kivara Corp")
            .map(|node| node.key.clone())
            .unwrap_or_default();
        assert!(!key.is_empty(), "top node must carry its dedup key");
        assert!(
            graph
                .edges
                .iter()
                .any(|edge| edge.source == key || edge.target == key),
            "entities sharing a chunk must produce a co-occurrence edge"
        );
        assert!(graph.edges.iter().all(|edge| {
            graph.nodes.iter().any(|node| node.key == edge.source)
                && graph.nodes.iter().any(|node| node.key == edge.target)
        }));
    }

    #[test]
    fn collections_isolate_documents_and_searches() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "alpha.md",
            DocKind::Text,
            "alpha",
            &[chunk("shared zebra quartz fact about alpha")],
        ));
        expect_ok(storage.add_document_in_collection(
            "beta.md",
            "tenant-b",
            DocKind::Text,
            "beta",
            &[chunk("shared zebra quartz fact about beta")],
        ));

        // Both live in their own collection with distinct list semantics.
        let collections = expect_ok(storage.collections());
        assert_eq!(
            collections,
            vec!["default".to_string(), "tenant-b".to_string()]
        );

        // Collection-scoped search only sees that tenant's chunk.
        let filter = SearchFilter {
            document_path: None,
            collection: Some("tenant-b".into()),
            metadata: None,
            embedding_model: None,
            metric: None,
        };
        let hits = expect_ok(storage.search_lexical("zebra quartz", 5, Some(&filter)));
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].collection, "tenant-b");

        // No collection filter searches everything (backward compatible).
        let all = expect_ok(storage.search_lexical("zebra quartz", 5, None));
        assert_eq!(all.len(), 2);

        // Stats scoped per collection.
        let scoped = expect_ok(storage.stats_in_collection(Some("tenant-b")));
        assert_eq!(scoped.documents, 1);
        assert_eq!(scoped.chunks, 1);
        let global = expect_ok(storage.stats());
        assert_eq!(global.documents, 2);

        // Same path can be re-ingested into a different collection.
        expect_ok(storage.add_document_in_collection(
            "alpha.md",
            "tenant-b",
            DocKind::Text,
            "alpha-v2",
            &[chunk("alpha revised content for tenant b")],
        ));
        let scoped = expect_ok(storage.stats_in_collection(Some("tenant-b")));
        assert_eq!(scoped.documents, 2);

        // Deleting only the tenant-scoped document keeps the other tenant.
        assert!(expect_ok(
            storage.delete_document_in_collection("beta.md", Some("tenant-b"))
        ));
        let scoped = expect_ok(storage.stats_in_collection(Some("tenant-b")));
        assert_eq!(scoped.documents, 1);
        assert!(expect_ok(
            storage.delete_document_in_collection("alpha.md", Some("default"))
        ));
        let global = expect_ok(storage.stats());
        assert_eq!(global.documents, 1, "alpha.md remains in tenant-b");
    }

    #[test]
    fn metadata_filter_restricts_lanes_without_leaking_tenants() {
        use crate::filter::{MetadataFilter, Scalar};

        let storage = expect_ok(Storage::open_in_memory());
        let code = chunk("fn ingest_data() { payload(); }");
        let code = Chunk {
            metadata: serde_json::json!({ "kind": "code", "language": "rust" }),
            ..code
        };
        let prose = chunk("retry policy prose text");
        let prose = Chunk {
            metadata: serde_json::json!({ "kind": "text" }),
            ..prose
        };
        expect_ok(storage.add_document_in_collection(
            "service.rs",
            "tenant-a",
            DocKind::Code,
            "service",
            &[code],
        ));
        expect_ok(storage.add_document_in_collection(
            "notes.md",
            "tenant-b",
            DocKind::Text,
            "notes",
            &[prose],
        ));

        let predicate = MetadataFilter::and(
            MetadataFilter::eq("kind", Scalar::String("code".into())),
            MetadataFilter::eq("language", Scalar::String("rust".into())),
        );
        let filter = SearchFilter {
            document_path: None,
            collection: Some("tenant-a".into()),
            metadata: Some(predicate),
            embedding_model: None,
            metric: None,
        };
        let hits =
            expect_ok(storage.search_lexical("ingest_data payload retry policy", 5, Some(&filter)));
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].collection, "tenant-a");
        assert_eq!(hits[0].metadata["language"], "rust");

        // The same predicate on the other collection matches nothing.
        let other = SearchFilter {
            document_path: None,
            collection: Some("tenant-b".into()),
            metadata: Some(MetadataFilter::eq("kind", Scalar::String("code".into()))),
            embedding_model: None,
            metric: None,
        };
        assert!(expect_ok(storage.search_lexical("retry policy", 5, Some(&other))).is_empty());
    }

    #[test]
    fn v3_file_migrates_to_v5_with_collections() {
        let dir = expect_ok(tempfile::tempdir());
        let db_path = dir.path().join("v3.kiv");
        // Build a v3 file: current build creates v4, so explicitly construct
        // the v3 documents table shape and tag the version.
        {
            let raw = expect_ok(Connection::open(&db_path));
            expect_ok(raw.execute_batch(
                "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                 CREATE TABLE documents (id INTEGER PRIMARY KEY, path TEXT UNIQUE, kind TEXT, blake3_hash TEXT UNIQUE, byte_len INTEGER, chunk_count INTEGER, created_at INTEGER, updated_at INTEGER);
                 CREATE TABLE chunks (id INTEGER PRIMARY KEY, document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE, seq INTEGER, content TEXT, char_len INTEGER, token_estimate INTEGER, hierarchy_path TEXT, heading_level INTEGER, metadata TEXT);
                 CREATE TABLE embeddings (chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE, model TEXT, dim INTEGER, quantization TEXT, vector BLOB);
                 CREATE TABLE vector_index (model TEXT PRIMARY KEY, dim INTEGER, built_at INTEGER, chunk_count INTEGER, graph BLOB);
                 CREATE TABLE entities (id INTEGER PRIMARY KEY, key TEXT UNIQUE, display TEXT, kind TEXT, occurrences INTEGER);
                 CREATE TABLE chunk_entities (chunk_id INTEGER, entity_id INTEGER, PRIMARY KEY (chunk_id, entity_id)) WITHOUT ROWID;
                 CREATE VIRTUAL TABLE chunks_fts USING fts5(content, hierarchy_path, content='chunks', content_rowid='id');
                 CREATE TRIGGER chunks_fts_ai AFTER INSERT ON chunks BEGIN INSERT INTO chunks_fts(rowid, content, hierarchy_path) VALUES (new.id, new.content, new.hierarchy_path); END;
                 CREATE TRIGGER chunks_fts_ad AFTER DELETE ON chunks BEGIN INSERT INTO chunks_fts(chunks_fts, rowid, content, hierarchy_path) VALUES ('delete', old.id, old.content, old.hierarchy_path); END;
                 INSERT INTO meta VALUES ('schema_version', '3');
                 INSERT INTO documents (path, kind, blake3_hash, byte_len, chunk_count, created_at, updated_at) VALUES ('legacy.md', 'text', 'hash-legacy', 30, 1, 0, 0);
                 INSERT INTO chunks (document_id, seq, content, char_len, token_estimate, hierarchy_path, metadata) VALUES (1, 0, 'legacy content survives', 22, 6, '', '{}');
                 INSERT INTO entities (key, display, kind, occurrences) VALUES ('legacy', 'legacy', 'phrase', 1);
                 INSERT INTO chunk_entities VALUES (1, 1);
                 INSERT INTO vector_index VALUES ('model', 4, 0, 0, X'00');",
            ));
        }
        let storage = expect_ok(Storage::open(&db_path));
        let stats = expect_ok(storage.stats());
        assert_eq!(stats.schema_version, SCHEMA_VERSION);
        // Migrated document + entities + fts survived the rebuild.
        assert_eq!(stats.documents, 1);
        assert_eq!(stats.entities, 1);
        let hits = expect_ok(storage.search_lexical("legacy content", 5, None));
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].collection, "default");
        // Collections now work on the migrated file.
        expect_ok(storage.add_document_in_collection(
            "new.md",
            "tenant-new",
            DocKind::Text,
            "new",
            &[chunk("fresh content for tenant new")],
        ));
        let collections = expect_ok(storage.collections());
        assert_eq!(
            collections,
            vec!["default".to_string(), "tenant-new".to_string()]
        );
        // Same path can also be re-added under a different collection.
        expect_ok(storage.add_document_in_collection(
            "legacy.md",
            "tenant-new",
            DocKind::Text,
            "legacy-v2",
            &[chunk("legacy reindexed elsewhere")],
        ));
        expect_ok(storage.check_fts_integrity());
    }

    #[test]
    fn mmr_prefers_diverse_chunks_over_duplicates() {
        let storage = expect_ok(Storage::open_in_memory());
        let a = chunk("Rust error handling: retries use exponential backoff with jitter");
        let b = chunk("Rust error handling: retries use exponential backoff with jitter (repeat)");
        let c = chunk("Sourdough starter requires daily feeding with flour and water");
        expect_ok(storage.add_document(
            "dupes.md",
            DocKind::Text,
            "dupes",
            &[a.clone(), b.clone(), c.clone()],
        ));

        let id_of = |needle: &str| {
            expect_ok(storage.missing_embedding_chunk_ids("probe", 10))
                .into_iter()
                .find(|(_, content)| content.contains(needle))
                .map(|(id, _)| id)
                .unwrap_or_else(|| panic!("missing chunk for {needle}"))
        };
        let backoff = id_of("exponential backoff");
        let repeat = id_of("(repeat)");
        let sourdough = id_of("Sourdough");

        // Distinct vectors: backoff A and repeat B are almost identical; the
        // sourdough chunk is far away.
        expect_ok(storage.set_embedding(backoff, "m", &[1.0, 0.0, 0.0, 0.0]));
        expect_ok(storage.set_embedding(repeat, "m", &[0.999, 0.03, 0.0, 0.0]));
        expect_ok(storage.set_embedding(sourdough, "m", &[0.0, 1.0, 0.0, 0.0]));

        let query = "rust error handling retries";
        // A vector close to the backoff chunks: the vector lane surfaces all
        // three chunks (including the sourdough one) so MMR has a full pool.
        let hits = expect_ok(storage.search_hybrid_with_mmr(
            query,
            Some(&[1.0, 0.0, 0.0, 0.0]),
            3,
            None,
            false,
            0.3,
        ));
        let ids: Vec<i64> = hits.iter().map(|hit| hit.chunk_id).collect();
        assert_eq!(ids.len(), 3);
        assert_eq!(ids[0], backoff, "highest relevance first");
        assert!(
            ids.iter().position(|id| *id == sourdough).unwrap_or(99)
                < ids.iter().position(|id| *id == repeat).unwrap_or(99),
            "diverse chunk outranks the near-duplicate under MMR: {ids:?}"
        );

        // Pure relevance (lambda = 1) keeps the near-duplicate order instead.
        let relevance = expect_ok(storage.search_hybrid_with_mmr(
            query,
            Some(&[1.0, 0.0, 0.0, 0.0]),
            3,
            None,
            false,
            1.0,
        ));
        let ids: Vec<i64> = relevance.iter().map(|hit| hit.chunk_id).collect();
        assert_eq!(ids, vec![backoff, repeat, sourdough]);
    }

    #[test]
    fn delete_prunes_orphaned_entities_and_invalidates_index() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "entities.md",
            DocKind::Text,
            "entities",
            &[chunk("Kivara Corp released the engine")],
        ));
        assert_eq!(expect_ok(storage.stats()).entities, 1);
        assert!(expect_ok(storage.delete_document("entities.md")));
        let stats = expect_ok(storage.stats());
        assert_eq!(stats.documents, 0);
        assert_eq!(stats.entities, 0, "orphaned entities must be pruned");
        expect_ok(storage.check_fts_integrity());
    }

    #[test]
    fn doctor_healthy_store_reports_no_issues() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "doc.md",
            DocKind::Text,
            "doc",
            &[chunk("Kivara Corp healthy store content")],
        ));
        expect_ok(storage.set_embedding(
            expect_ok(storage.missing_embedding_chunk_ids("m", 10))[0].0,
            "m",
            &[1.0, 0.0, 0.0, 0.0],
        ));
        expect_ok(storage.persist_vector_index("m"));

        let report = expect_ok(storage.diagnose());
        assert!(report.healthy, "issues: {:?}", report.issues);
        assert!(report.issues.is_empty());
        assert_eq!(report.documents, 1);
        assert_eq!(report.collections, vec!["default".to_string()]);

        // Repairing a healthy store is a no-op.
        assert_eq!(expect_ok(storage.repair()), 0);
        assert!(expect_ok(storage.diagnose()).healthy);
    }

    #[test]
    fn doctor_detects_and_repairs_fts_corruption_without_data_loss() {
        let dir = expect_ok(tempfile::tempdir());
        let storage = expect_ok(Storage::open(dir.path().join("fts.kiv")));
        expect_ok(storage.add_document(
            "doc.md",
            DocKind::Text,
            "doc",
            &[chunk("recoverable unique content for fts")],
        ));

        // Corrupt the FTS shadow tables directly (simulated crash damage).
        let corrupted = {
            let conn = self_conn_for_test(&storage);
            conn.execute("DELETE FROM chunks_fts_data", []).is_ok()
                || conn.execute("DELETE FROM chunks_fts_index", []).is_ok()
        };
        assert!(corrupted, "shadow table corruption must be applicable");

        let report = expect_ok(storage.diagnose());
        assert!(!report.healthy);
        assert!(
            report
                .issues
                .iter()
                .any(|issue| issue.component == "fts5" && issue.repairable)
        );

        let fixed = expect_ok(storage.repair());
        assert!(fixed >= 1);
        assert!(expect_ok(storage.diagnose()).healthy);

        // 100% data recovery: chunks intact and searchable again.
        let hits = expect_ok(storage.search_lexical("recoverable unique content", 5, None));
        assert_eq!(hits.len(), 1);
        expect_ok(storage.check_fts_integrity());
    }

    #[test]
    fn doctor_detects_and_repairs_corrupt_kvhx_blob() {
        let dir = expect_ok(tempfile::tempdir());
        let storage = expect_ok(Storage::open(dir.path().join("kvhx.kiv")));
        expect_ok(storage.add_document(
            "vec.md",
            DocKind::Text,
            "vec",
            &[chunk("cats purr loudly")],
        ));
        let chunk_id = expect_ok(storage.missing_embedding_chunk_ids("m1", 10))[0].0;
        expect_ok(storage.set_embedding(chunk_id, "m1", &[1.0, 0.0, 0.0, 0.0]));
        expect_ok(storage.persist_vector_index("m1"));

        // Corrupt the persisted graph blob (bad magic).
        {
            let conn = self_conn_for_test(&storage);
            expect_ok(conn.execute("UPDATE vector_index SET graph = X'00'", []));
        }

        let report = expect_ok(storage.diagnose());
        assert!(!report.healthy);
        assert!(report.issues.iter().any(|issue| issue.component == "kvhx"));

        let fixed = expect_ok(storage.repair());
        assert!(fixed >= 1);
        assert!(expect_ok(storage.diagnose()).healthy);

        // No data loss: the graph rebuilds lazily from embeddings and search
        // works again.
        let filter = SearchFilter {
            document_path: None,
            collection: None,
            metadata: None,
            embedding_model: Some("m1".into()),
            metric: None,
        };
        let hits = expect_ok(storage.search_vector(&[1.0, 0.0, 0.0, 0.0], 2, Some(&filter)));
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].chunk_id, chunk_id);
    }

    #[test]
    fn doctor_detects_dangling_kvhx_chunk_ids_and_stale_dimensions() {
        let dir = expect_ok(tempfile::tempdir());
        let storage = expect_ok(Storage::open(dir.path().join("dangling.kiv")));
        expect_ok(storage.add_document(
            "vec.md",
            DocKind::Text,
            "vec",
            &[chunk("dangling pointer target")],
        ));
        let chunk_id = expect_ok(storage.missing_embedding_chunk_ids("m1", 10))[0].0;
        expect_ok(storage.set_embedding(chunk_id, "m1", &[1.0, 0.0, 0.0, 0.0]));
        expect_ok(storage.persist_vector_index("m1"));

        // Remove the chunk without invalidating the persisted graph: the blob
        // now dangles. (Raw delete bypasses doctor-adjacent bookkeeping.)
        {
            let conn = self_conn_for_test(&storage);
            expect_ok(conn.execute(
                "DELETE FROM embeddings WHERE chunk_id = ?1",
                params![chunk_id],
            ));
            expect_ok(conn.execute("DELETE FROM chunks WHERE id = ?1", params![chunk_id]));
        }

        let report = expect_ok(storage.diagnose());
        assert!(
            report
                .issues
                .iter()
                .any(|issue| issue.component == "kvhx" && issue.repairable)
        );

        let fixed = expect_ok(storage.repair());
        assert!(fixed >= 1);
        assert!(expect_ok(storage.diagnose()).healthy);
    }

    #[test]
    fn doctor_detects_and_prunes_orphaned_entities() {
        let dir = expect_ok(tempfile::tempdir());
        let storage = expect_ok(Storage::open(dir.path().join("orphans.kiv")));
        expect_ok(storage.add_document(
            "doc.md",
            DocKind::Text,
            "doc",
            &[chunk("Kivara Corp linked entity")],
        ));
        // Manually inject an entity with no edges (legacy crash artifact).
        {
            let conn = self_conn_for_test(&storage);
            expect_ok(conn.execute(
                "INSERT INTO entities (key, display, kind, occurrences) VALUES ('ghost', 'Ghost', 'phrase', 1)",
                [],
            ));
        }
        let report = expect_ok(storage.diagnose());
        assert!(
            report
                .issues
                .iter()
                .any(|issue| issue.component == "graph" && issue.repairable)
        );

        let fixed = expect_ok(storage.repair());
        assert!(fixed >= 1);
        assert!(expect_ok(storage.diagnose()).healthy);
        // The linked entity survives; only the orphan was pruned.
        let stats = expect_ok(storage.stats());
        assert_eq!(stats.entities, 1);
    }

    #[test]
    fn doctor_repair_compacts_the_wal() {
        let dir = expect_ok(tempfile::tempdir());
        let db_path = dir.path().join("doctor.kiv");
        let storage = expect_ok(Storage::open(&db_path));
        expect_ok(storage.add_document("doc.md", DocKind::Text, "doc", &[chunk("wal content")]));
        let wal_path = dir.path().join("doctor.kiv-wal");
        // A WAL file exists while the connection is open with unflushed frames.
        let wal_exists_before = wal_path.exists();
        let fixed = expect_ok(storage.repair());
        let _ = fixed;
        if wal_exists_before {
            assert_eq!(
                std::fs::metadata(&wal_path)
                    .map(|meta| meta.len())
                    .unwrap_or(0),
                0,
                "wal_checkpoint(TRUNCATE) must empty the WAL"
            );
        }
    }

    /// Raw connection for test-time corruption injection (bypasses Storage
    /// invariants on purpose).
    fn self_conn_for_test(storage: &Storage) -> rusqlite::Connection {
        // Corruption tests need raw SQL on the same database file; an
        // in-memory store yields an independent handle, so those use files.
        match storage.path() {
            Some(path) => rusqlite::Connection::open(path).expect("raw open"),
            None => rusqlite::Connection::open_in_memory().expect("memory open"),
        }
    }

    #[test]
    fn document_chunks_lists_in_order_and_handles_unknown() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "doc.md",
            DocKind::Text,
            "doc",
            &[chunk("first part"), chunk("second part")],
        ));
        let chunks = expect_ok(storage.document_chunks("doc.md"));
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].seq, 0);
        assert_eq!(chunks[1].seq, 1);
        assert!(chunks[0].content.contains("first part"));
        assert_eq!(chunks[0].hierarchy_path, "root");
        assert!(expect_ok(storage.document_chunks("missing.md")).is_empty());
    }
}
