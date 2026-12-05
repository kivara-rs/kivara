//! Bundle-level services built on top of the transactional [`Storage`] engine.
//!
//! Everything here lives **inside** the `.kiv` bundle: named snapshots,
//! self-evaluation cases, human relevance annotations, local retrieval
//! telemetry, the content-addressed embedding cache and the public-only view
//! used by the static HTML exporter. No network calls, no external state.
//!
//! The module also owns legacy-bundle migration (`.kivra` → `.kiv`), which
//! uses SQLite's `VACUUM INTO` so WAL-resident data is never lost.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};

#[cfg(test)]
use crate::error::KivaraError;
use crate::error::{Result, StorageError};
use crate::eval::EvalCase;
use crate::healing::chunk_fingerprint;
use crate::paths::{MigrationPlan, plan_migration};
use crate::privacy::Visibility;
use crate::snapshot::{
    BundleDiff, SnapshotChunk, SnapshotDocument, SnapshotInfo, SnapshotPayload, diff_payloads,
};
use crate::storage::{SCHEMA_VERSION, Storage, decode_embedding, encode_f32, unix_now};

/// A human good/bad relevance annotation stored in the bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Annotation {
    /// Row id.
    pub id: i64,
    /// Query the result was retrieved for.
    pub query: String,
    /// Annotated chunk id, if the result was chunk-specific.
    pub chunk_id: Option<i64>,
    /// Annotated document path (or empty for query-level feedback).
    pub document_path: String,
    /// `good` or `bad`.
    pub verdict: String,
    /// Optional free-text note.
    pub note: String,
    /// Creation timestamp (unix seconds).
    pub created_at: i64,
}

/// Local retrieval observability snapshot (zero external telemetry).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Observability {
    /// Number of recorded query events.
    pub queries: usize,
    /// Mean end-to-end retrieval latency in milliseconds.
    pub avg_latency_ms: f64,
    /// 95th-percentile latency in milliseconds.
    pub p95_latency_ms: f64,
    /// Mean number of returned hits per query.
    pub avg_hit_count: f64,
    /// Fraction of queries that returned at least one hit.
    pub hit_rate: f64,
    /// Fraction of queries that triggered at least one embedding fallback.
    pub fallback_rate: f64,
    /// Total number of recorded fallback events.
    pub total_fallbacks: i64,
    /// Good result annotations.
    pub good_annotations: usize,
    /// Bad result annotations.
    pub bad_annotations: usize,
    /// Stored evaluation cases.
    pub eval_cases: usize,
}

/// One public chunk prepared for the self-contained HTML export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportedChunk {
    /// Chunk row id.
    pub chunk_id: i64,
    /// Owning document path.
    pub document_path: String,
    /// Logical collection.
    pub collection: String,
    /// Position within the document.
    pub seq: i64,
    /// Chunk text (private chunks are never included).
    pub content: String,
    /// Joined heading hierarchy.
    pub hierarchy_path: String,
    /// Chunk metadata.
    pub metadata: serde_json::Value,
    /// Embedding model, when a stored vector is available.
    pub model: Option<String>,
    /// Decoded dense embedding, when available.
    pub vector: Option<Vec<f32>>,
}

/// Outcome of a rollback operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RollbackOutcome {
    /// Name of the snapshot restored.
    pub snapshot: String,
    /// Documents restored.
    pub documents: usize,
    /// Chunks restored.
    pub chunks: usize,
    /// Snapshot format version restored.
    pub format: u32,
}

/// Outcome of a legacy-bundle migration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MigrationOutcome {
    /// The requested path was already a current `.kiv` bundle.
    AlreadyCurrent {
        /// Existing `.kiv` path.
        path: PathBuf,
    },
    /// A legacy `.kivra` bundle was migrated to `.kiv`.
    Migrated {
        /// Legacy source path (kept as a backup).
        source: PathBuf,
        /// New `.kiv` path.
        target: PathBuf,
        /// Schema version of the migrated bundle.
        schema_version: u32,
    },
}

/// Content-addressed cache key for one `(text, model)` embedding.
///
/// BLAKE3 over `model_id || 0xff || text`, so the same text embedded by two
/// different models never collides and a model rename invalidates entries
/// naturally.
#[must_use]
pub fn embedding_cache_key(text: &str, model_id: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(model_id.as_bytes());
    hasher.update(&[0xff]);
    hasher.update(text.as_bytes());
    hasher.finalize().to_hex().to_string()
}

impl Storage {
    // ---------------------------------------------------------------------
    // Snapshots, diff and rollback
    // ---------------------------------------------------------------------

    /// Captures the current document/chunk state as a snapshot payload.
    ///
    /// Embeddings, FTS rows, HNSW graphs and entity links are intentionally
    /// excluded: they are derived artifacts rebuilt after a rollback (cheaply,
    /// via the content-addressed embedding cache).
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn capture_payload(&self) -> Result<SnapshotPayload> {
        let conn = self.conn().lock();
        let mut payload = SnapshotPayload::empty(unix_now(), SCHEMA_VERSION);
        {
            let mut stmt = conn.prepare(
                "SELECT path, collection, kind, blake3_hash, byte_len, created_at, updated_at \
                 FROM documents ORDER BY collection, path",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok(SnapshotDocument {
                    path: row.get(0)?,
                    collection: row.get(1)?,
                    kind: row.get(2)?,
                    blake3_hash: row.get(3)?,
                    byte_len: row.get(4)?,
                    created_at: row.get(5)?,
                    updated_at: row.get(6)?,
                })
            })?;
            for row in rows {
                payload.documents.push(row?);
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT d.path, d.collection, c.seq, c.content, c.hierarchy_path, \
                        c.heading_level, c.metadata, c.visibility \
                 FROM chunks c JOIN documents d ON d.id = c.document_id \
                 ORDER BY d.collection, d.path, c.seq",
            )?;
            let rows = stmt.query_map([], |row| {
                let content: String = row.get(3)?;
                Ok(SnapshotChunk {
                    document_path: row.get(0)?,
                    collection: row.get(1)?,
                    seq: row.get(2)?,
                    chunk_hash: chunk_fingerprint(&content),
                    content,
                    hierarchy_path: row.get(4)?,
                    heading_level: row.get(5)?,
                    metadata: row.get(6)?,
                    visibility: row.get(7)?,
                })
            })?;
            for row in rows {
                payload.chunks.push(row?);
            }
        }
        Ok(payload)
    }

    /// Stores a named snapshot of the current bundle.
    ///
    /// # Errors
    /// Fails on SQLite/JSON errors, an empty name, or a duplicate name.
    pub fn create_snapshot(&self, name: &str, note: &str) -> Result<SnapshotInfo> {
        if name.trim().is_empty() {
            return Err(
                StorageError::InvalidBundleState("snapshot name must not be empty".into()).into(),
            );
        }
        let payload = self.capture_payload()?;
        let bytes = serde_json::to_vec(&payload)?;
        let created_at = unix_now();
        let conn = self.conn().lock();
        let exists: Option<i64> = conn
            .query_row(
                "SELECT id FROM snapshots WHERE name = ?1",
                params![name],
                |row| row.get(0),
            )
            .optional()?;
        if exists.is_some() {
            return Err(StorageError::SnapshotAlreadyExists(name.to_string()).into());
        }
        conn.execute(
            "INSERT INTO snapshots (name, created_at, note, payload) VALUES (?1, ?2, ?3, ?4)",
            params![name, created_at, note, bytes],
        )?;
        let id = conn.last_insert_rowid();
        Ok(SnapshotInfo {
            id,
            name: name.to_string(),
            created_at,
            note: note.to_string(),
            documents: payload.document_count(),
            chunks: payload.chunk_count(),
            bytes: bytes.len(),
        })
    }

    /// Lists stored snapshots (newest first), without loading payloads.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn list_snapshots(&self) -> Result<Vec<SnapshotInfo>> {
        let conn = self.conn().lock();
        let mut stmt = conn.prepare(
            "SELECT id, name, created_at, note, payload FROM snapshots \
             ORDER BY created_at DESC, id DESC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, Vec<u8>>(4)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, name, created_at, note, bytes) = row?;
            let (documents, chunks) = match serde_json::from_slice::<SnapshotPayload>(&bytes) {
                Ok(payload) => (payload.document_count(), payload.chunk_count()),
                Err(_) => (0, 0),
            };
            out.push(SnapshotInfo {
                id,
                name,
                created_at,
                note,
                documents,
                chunks,
                bytes: bytes.len(),
            });
        }
        Ok(out)
    }

    /// Loads and decodes a stored snapshot payload by name.
    ///
    /// # Errors
    /// Fails on SQLite/JSON errors or an unknown snapshot name.
    pub fn snapshot_payload(&self, name: &str) -> Result<SnapshotPayload> {
        let conn = self.conn().lock();
        let bytes: Option<Vec<u8>> = conn
            .query_row(
                "SELECT payload FROM snapshots WHERE name = ?1",
                params![name],
                |row| row.get(0),
            )
            .optional()?;
        let Some(bytes) = bytes else {
            return Err(StorageError::SnapshotNotFound(name.to_string()).into());
        };
        let payload: SnapshotPayload = serde_json::from_slice(&bytes)?;
        if payload.format != crate::snapshot::SNAPSHOT_FORMAT {
            return Err(StorageError::InvalidBundleState(format!(
                "unsupported snapshot format {}",
                payload.format
            ))
            .into());
        }
        Ok(payload)
    }

    /// Diffs two named snapshots (`from` is the older side).
    ///
    /// # Errors
    /// Fails on SQLite/JSON errors or an unknown snapshot name.
    pub fn diff_snapshots(&self, from: &str, to: &str) -> Result<BundleDiff> {
        let older = self.snapshot_payload(from)?;
        let newer = self.snapshot_payload(to)?;
        Ok(diff_payloads(&older, &newer, from, to))
    }

    /// Diffs a named snapshot against the current bundle state.
    ///
    /// # Errors
    /// Fails on SQLite/JSON errors or an unknown snapshot name.
    pub fn diff_current(&self, name: &str) -> Result<BundleDiff> {
        let older = self.snapshot_payload(name)?;
        let newer = self.capture_payload()?;
        Ok(diff_payloads(&older, &newer, name, "current"))
    }

    /// Restores documents and chunks from a named snapshot.
    ///
    /// Derived artifacts (embeddings, FTS rows, entity links and HNSW blobs)
    /// are rebuilt by the caller's normal `embed-missing` pass; the embedding
    /// cache makes that pass cheap. Snapshots themselves are preserved so a
    /// rollback can be repeated or undone with another rollback.
    ///
    /// # Errors
    /// Fails on SQLite/JSON errors or an unknown snapshot name.
    pub fn rollback(&self, name: &str) -> Result<RollbackOutcome> {
        let payload = self.snapshot_payload(name)?;
        let mut conn = self.conn().lock();
        let tx = conn.transaction()?;
        tx.execute_batch("DELETE FROM documents; DELETE FROM vector_index; DELETE FROM entities;")?;

        let mut document_ids: BTreeMap<(String, String), i64> = BTreeMap::new();
        for document in &payload.documents {
            tx.execute(
                "INSERT INTO documents \
                 (path, kind, blake3_hash, byte_len, chunk_count, created_at, updated_at, collection) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    document.path,
                    document.kind,
                    document.blake3_hash,
                    document.byte_len,
                    0i64,
                    document.created_at,
                    document.updated_at,
                    document.collection
                ],
            )?;
            document_ids.insert(
                (document.collection.clone(), document.path.clone()),
                tx.last_insert_rowid(),
            );
        }
        let mut restored = 0usize;
        for chunk in &payload.chunks {
            let Some(document_id) = document_ids
                .get(&(chunk.collection.clone(), chunk.document_path.clone()))
                .copied()
            else {
                continue;
            };
            tx.execute(
                "INSERT INTO chunks \
                 (document_id, seq, content, char_len, token_estimate, hierarchy_path, heading_level, metadata, visibility) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    document_id,
                    chunk.seq,
                    chunk.content,
                    chunk.content.chars().count() as i64,
                    chunk.content.chars().count() as i64 / 4,
                    chunk.hierarchy_path,
                    chunk.heading_level,
                    chunk.metadata,
                    chunk.visibility
                ],
            )?;
            restored += 1;
        }
        tx.execute_batch(
            "UPDATE documents SET chunk_count = \
             (SELECT COUNT(*) FROM chunks WHERE chunks.document_id = documents.id);",
        )?;
        tx.commit()?;
        drop(conn);
        self.invalidate_index();
        Ok(RollbackOutcome {
            snapshot: name.to_string(),
            documents: payload.document_count(),
            chunks: restored,
            format: payload.format,
        })
    }

    /// Deletes a named snapshot.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn delete_snapshot(&self, name: &str) -> Result<bool> {
        let conn = self.conn().lock();
        Ok(conn.execute("DELETE FROM snapshots WHERE name = ?1", params![name])? > 0)
    }

    // ---------------------------------------------------------------------
    // Self-evaluating bundles
    // ---------------------------------------------------------------------

    /// Adds an evaluation case to the bundle.
    ///
    /// # Errors
    /// Fails on SQLite errors or an empty query/expected id.
    pub fn add_eval_case(
        &self,
        query: &str,
        expected_id: &str,
        language: &str,
        note: &str,
    ) -> Result<EvalCase> {
        if query.trim().is_empty() || expected_id.trim().is_empty() {
            return Err(StorageError::InvalidBundleState(
                "eval query and expected id must not be empty".into(),
            )
            .into());
        }
        let conn = self.conn().lock();
        conn.execute(
            "INSERT INTO eval_cases (query, expected_id, language, note, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![query, expected_id, language, note, unix_now()],
        )?;
        Ok(EvalCase {
            id: conn.last_insert_rowid(),
            query: query.to_string(),
            expected_id: expected_id.to_string(),
            language: language.to_string(),
            note: note.to_string(),
        })
    }

    /// Lists all evaluation cases (creation order).
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn eval_cases(&self) -> Result<Vec<EvalCase>> {
        let conn = self.conn().lock();
        let mut stmt = conn
            .prepare("SELECT id, query, expected_id, language, note FROM eval_cases ORDER BY id")?;
        let rows = stmt.query_map([], |row| {
            Ok(EvalCase {
                id: row.get(0)?,
                query: row.get(1)?,
                expected_id: row.get(2)?,
                language: row.get(3)?,
                note: row.get(4)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Deletes an evaluation case by id.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn delete_eval_case(&self, id: i64) -> Result<bool> {
        let conn = self.conn().lock();
        Ok(conn.execute("DELETE FROM eval_cases WHERE id = ?1", params![id])? > 0)
    }

    // ---------------------------------------------------------------------
    // Human annotations and local observability
    // ---------------------------------------------------------------------

    /// Records a good/bad relevance annotation.
    ///
    /// # Errors
    /// Fails on SQLite errors, an empty query, or a verdict other than
    /// `good`/`bad`.
    pub fn add_annotation(
        &self,
        query: &str,
        chunk_id: Option<i64>,
        document_path: &str,
        verdict: &str,
        note: &str,
    ) -> Result<Annotation> {
        if query.trim().is_empty() {
            return Err(StorageError::InvalidBundleState(
                "annotation query must not be empty".into(),
            )
            .into());
        }
        let verdict = verdict.trim().to_ascii_lowercase();
        if verdict != "good" && verdict != "bad" {
            return Err(StorageError::InvalidBundleState(
                "annotation verdict must be 'good' or 'bad'".into(),
            )
            .into());
        }
        let conn = self.conn().lock();
        conn.execute(
            "INSERT INTO annotations (query, chunk_id, document_path, verdict, note, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![query, chunk_id, document_path, verdict, note, unix_now()],
        )?;
        Ok(Annotation {
            id: conn.last_insert_rowid(),
            query: query.to_string(),
            chunk_id,
            document_path: document_path.to_string(),
            verdict,
            note: note.to_string(),
            created_at: unix_now(),
        })
    }

    /// Lists annotations, newest first, optionally restricted to one query.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn annotations(&self, query: Option<&str>) -> Result<Vec<Annotation>> {
        let conn = self.conn().lock();
        let mut out = Vec::new();
        if let Some(query) = query {
            let mut stmt = conn.prepare(
                "SELECT id, query, chunk_id, document_path, verdict, note, created_at \
                 FROM annotations WHERE query = ?1 ORDER BY id DESC",
            )?;
            let rows = stmt.query_map(params![query], map_annotation)?;
            for row in rows {
                out.push(row?);
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT id, query, chunk_id, document_path, verdict, note, created_at \
                 FROM annotations ORDER BY id DESC",
            )?;
            let rows = stmt.query_map([], map_annotation)?;
            for row in rows {
                out.push(row?);
            }
        }
        Ok(out)
    }

    /// Records one retrieval event for the local observability panel.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn record_query_event(
        &self,
        latency_ms: f64,
        hit_count: usize,
        fallback_count: usize,
        lane: &str,
    ) -> Result<()> {
        let conn = self.conn().lock();
        conn.execute(
            "INSERT INTO query_events (created_at, latency_ms, hit_count, fallback_count, lane) \
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                unix_now(),
                latency_ms,
                hit_count as i64,
                fallback_count as i64,
                lane
            ],
        )?;
        Ok(())
    }

    /// Computes the local retrieval observability snapshot.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn observability(&self) -> Result<Observability> {
        let conn = self.conn().lock();
        let (
            queries,
            total_latency,
            total_hits,
            total_fallbacks,
            queries_with_hits,
            queries_with_fallback,
        ): (i64, f64, i64, i64, i64, i64) = conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(latency_ms), 0.0), COALESCE(SUM(hit_count), 0), \
                    COALESCE(SUM(fallback_count), 0), \
                    COALESCE(SUM(CASE WHEN hit_count > 0 THEN 1 ELSE 0 END), 0), \
                    COALESCE(SUM(CASE WHEN fallback_count > 0 THEN 1 ELSE 0 END), 0) \
             FROM query_events",
            [],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                ))
            },
        )?;
        let mut latencies: Vec<f64> = {
            let mut stmt = conn.prepare("SELECT latency_ms FROM query_events")?;
            let rows = stmt.query_map([], |row| row.get::<_, f64>(0))?;
            let mut values = Vec::new();
            for row in rows {
                values.push(row?);
            }
            values
        };
        latencies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p95_latency_ms = if latencies.is_empty() {
            0.0
        } else {
            let index = ((latencies.len() as f64 * 0.95).ceil() as usize)
                .saturating_sub(1)
                .min(latencies.len() - 1);
            latencies[index]
        };
        let good: i64 = conn.query_row(
            "SELECT COUNT(*) FROM annotations WHERE verdict = 'good'",
            [],
            |row| row.get(0),
        )?;
        let bad: i64 = conn.query_row(
            "SELECT COUNT(*) FROM annotations WHERE verdict = 'bad'",
            [],
            |row| row.get(0),
        )?;
        let cases: i64 = conn.query_row("SELECT COUNT(*) FROM eval_cases", [], |row| row.get(0))?;
        let count = queries.max(0) as usize;
        let denominator = count as f64;
        Ok(Observability {
            queries: count,
            avg_latency_ms: if count == 0 {
                0.0
            } else {
                total_latency / denominator
            },
            p95_latency_ms,
            avg_hit_count: if count == 0 {
                0.0
            } else {
                total_hits as f64 / denominator
            },
            hit_rate: if count == 0 {
                0.0
            } else {
                queries_with_hits as f64 / denominator
            },
            fallback_rate: if count == 0 {
                0.0
            } else {
                queries_with_fallback as f64 / denominator
            },
            total_fallbacks,
            good_annotations: good.max(0) as usize,
            bad_annotations: bad.max(0) as usize,
            eval_cases: cases.max(0) as usize,
        })
    }

    // ---------------------------------------------------------------------
    // Content-addressed embedding cache
    // ---------------------------------------------------------------------

    /// Looks up a cached embedding by `(text, model)` content key.
    ///
    /// # Errors
    /// Fails on SQLite errors or a malformed cached blob.
    pub fn cached_embedding(&self, text: &str, model: &str) -> Result<Option<Vec<f32>>> {
        let key = embedding_cache_key(text, model);
        let conn = self.conn().lock();
        let blob: Option<Vec<u8>> = conn
            .query_row(
                "SELECT vector FROM embedding_cache WHERE cache_key = ?1 AND model = ?2",
                params![key, model],
                |row| row.get(0),
            )
            .optional()?;
        match blob {
            Some(bytes) => Ok(Some(crate::storage::decode_f32(&bytes)?)),
            None => Ok(None),
        }
    }

    /// Stores an embedding in the content-addressed cache.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn cache_embedding(&self, text: &str, model: &str, vector: &[f32]) -> Result<()> {
        let key = embedding_cache_key(text, model);
        let conn = self.conn().lock();
        conn.execute(
            "INSERT INTO embedding_cache (cache_key, model, dim, vector, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5) \
             ON CONFLICT(cache_key, model) DO UPDATE SET \
                 dim = excluded.dim, vector = excluded.vector, created_at = excluded.created_at",
            params![
                key,
                model,
                vector.len() as i64,
                encode_f32(vector),
                unix_now()
            ],
        )?;
        Ok(())
    }

    /// Number of cached embeddings.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn cached_embedding_count(&self) -> Result<usize> {
        let conn = self.conn().lock();
        let count: i64 =
            conn.query_row("SELECT COUNT(*) FROM embedding_cache", [], |row| row.get(0))?;
        Ok(count.max(0) as usize)
    }

    // ---------------------------------------------------------------------
    // Static HTML export data
    // ---------------------------------------------------------------------

    /// Returns all **public** chunks with their decoded dense vectors.
    ///
    /// Chunks whose column or metadata visibility tag is `private` are
    /// excluded entirely — no text, path or vector ever leaves the bundle.
    ///
    /// # Errors
    /// Fails on SQLite/JSON errors.
    pub fn public_chunks(&self) -> Result<Vec<ExportedChunk>> {
        let conn = self.conn().lock();
        let mut stmt = conn.prepare(
            "SELECT c.id, d.path, d.collection, c.seq, c.content, c.hierarchy_path, \
                    c.metadata, c.visibility, e.model, e.vector, e.quantization \
             FROM chunks c JOIN documents d ON d.id = c.document_id \
             LEFT JOIN embeddings e ON e.chunk_id = c.id \
             WHERE c.visibility = 'public' ORDER BY c.id",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, i64>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, String>(6)?,
                row.get::<_, String>(7)?,
                row.get::<_, Option<String>>(8)?,
                row.get::<_, Option<Vec<u8>>>(9)?,
                row.get::<_, Option<String>>(10)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (
                chunk_id,
                document_path,
                collection,
                seq,
                content,
                hierarchy_path,
                metadata_text,
                visibility,
                model,
                blob,
                quantization,
            ) = row?;
            if Visibility::parse(&visibility) == Visibility::Private {
                continue;
            }
            let metadata: serde_json::Value =
                serde_json::from_str(&metadata_text).unwrap_or(serde_json::json!({}));
            if Visibility::from_metadata(&metadata) == Visibility::Private {
                continue;
            }
            let vector = match (blob, quantization) {
                (Some(bytes), Some(kind)) => decode_embedding(&bytes, &kind).ok(),
                _ => None,
            };
            out.push(ExportedChunk {
                chunk_id,
                document_path,
                collection,
                seq,
                content,
                hierarchy_path,
                metadata,
                model,
                vector,
            });
        }
        Ok(out)
    }
}

fn map_annotation(row: &rusqlite::Row<'_>) -> rusqlite::Result<Annotation> {
    Ok(Annotation {
        id: row.get(0)?,
        query: row.get(1)?,
        chunk_id: row.get(2)?,
        document_path: row.get(3)?,
        verdict: row.get(4)?,
        note: row.get(5)?,
        created_at: row.get(6)?,
    })
}

/// Diffs two bundle files by path (both `.kiv` and legacy `.kivra` accepted).
///
/// Opening each file performs the additive v5 migration if needed, so old
/// files can be compared without a manual conversion step.
///
/// # Errors
/// Fails on I/O or SQLite errors.
pub fn diff_bundle_files(from: &Path, to: &Path) -> Result<BundleDiff> {
    let older = Storage::open(from)?.capture_payload()?;
    let newer = Storage::open(to)?.capture_payload()?;
    Ok(diff_payloads(
        &older,
        &newer,
        &from.display().to_string(),
        &to.display().to_string(),
    ))
}

/// Migrates a legacy `.kivra` bundle to the canonical `.kiv` name.
///
/// The source is first opened (which applies the additive v5 migration and
/// checkpoints its WAL), then `VACUUM INTO` writes a compact, consistent
/// copy at the target path. The legacy file is deliberately kept as a
/// backup. Neither the source nor the target is ever silently overwritten.
///
/// # Errors
/// Fails on I/O or SQLite errors, a missing source, or an existing target.
pub fn migrate_bundle(path: &Path) -> Result<MigrationOutcome> {
    match plan_migration(path) {
        MigrationPlan::AlreadyCurrent { path } => {
            // Still open it so an older schema is upgraded in place.
            let _storage = Storage::open(&path)?;
            Ok(MigrationOutcome::AlreadyCurrent { path })
        }
        MigrationPlan::Migrate {
            source,
            target,
            target_exists,
        } => {
            if target_exists {
                return Err(StorageError::Migration(format!(
                    "target {} already exists; refusing to overwrite",
                    target.display()
                ))
                .into());
            }
            let storage = Storage::open(&source)?;
            let schema_version = storage.stats()?.schema_version;
            {
                let conn = storage.conn().lock();
                conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
                let target_text = target.to_string_lossy().to_string();
                conn.execute("VACUUM INTO ?1", params![target_text])?;
            }
            Ok(MigrationOutcome::Migrated {
                source,
                target,
                schema_version,
            })
        }
        MigrationPlan::Missing { source } => Err(StorageError::Migration(format!(
            "no bundle found at {} (nor its legacy sibling)",
            source.display()
        ))
        .into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunker::{Chunk, DocKind};
    use serde_json::json;

    fn chunk(content: &str, metadata: serde_json::Value) -> Chunk {
        let char_len = content.chars().count();
        Chunk {
            seq: 0,
            content: content.to_string(),
            hierarchy_path: Vec::new(),
            heading_level: None,
            char_len,
            token_estimate: char_len / 4,
            metadata,
        }
    }

    fn open() -> Result<Storage> {
        Storage::open_in_memory()
    }

    #[test]
    fn snapshots_capture_diff_and_rollback() -> Result<()> {
        let storage = open()?;
        storage.add_document(
            "a.md",
            DocKind::Markdown,
            "alpha text",
            &[chunk("alpha text", json!({}))],
        )?;
        let first = storage.create_snapshot("v1", "initial")?;
        assert_eq!(first.documents, 1);
        assert_eq!(first.chunks, 1);

        storage.add_document(
            "a.md",
            DocKind::Markdown,
            "beta text",
            &[chunk("beta text", json!({ "visibility": "private" }))],
        )?;
        storage.add_document(
            "b.md",
            DocKind::Markdown,
            "gamma",
            &[chunk("gamma", json!({}))],
        )?;
        storage.create_snapshot("v2", "edited")?;

        let diff = storage.diff_snapshots("v1", "v2")?;
        assert_eq!(diff.modified_documents, vec!["default::a.md"]);
        assert_eq!(diff.added_documents, vec!["default::b.md"]);
        assert_eq!(diff.visibility_changes, 1);
        assert!(!diff.is_empty());

        let current = storage.diff_current("v1")?;
        assert_eq!(current.added_documents, vec!["default::b.md"]);

        let outcome = storage.rollback("v1")?;
        assert_eq!(outcome.documents, 1);
        assert_eq!(outcome.chunks, 1);
        let restored = storage.document_chunks("a.md")?;
        assert_eq!(restored.len(), 1);
        assert_eq!(restored[0].content, "alpha text");
        assert!(storage.document_chunks("b.md")?.is_empty());
        // Snapshots survive rollback.
        assert_eq!(storage.list_snapshots()?.len(), 2);
        Ok(())
    }

    #[test]
    fn duplicate_and_missing_snapshots_are_typed_errors() -> Result<()> {
        let storage = open()?;
        storage.create_snapshot("dup", "")?;
        assert!(matches!(
            storage.create_snapshot("dup", ""),
            Err(KivaraError::Storage(StorageError::SnapshotAlreadyExists(_)))
        ));
        assert!(matches!(
            storage.snapshot_payload("missing"),
            Err(KivaraError::Storage(StorageError::SnapshotNotFound(_)))
        ));
        assert!(storage.delete_snapshot("dup")?);
        assert!(!storage.delete_snapshot("dup")?);
        Ok(())
    }

    #[test]
    fn eval_cases_are_persisted_and_deleted() -> Result<()> {
        let storage = open()?;
        let case = storage.add_eval_case("how to reset?", "docs/reset.md", "en", "core flow")?;
        assert_eq!(case.id, 1);
        let cases = storage.eval_cases()?;
        assert_eq!(cases.len(), 1);
        assert_eq!(cases[0].expected_id, "docs/reset.md");
        assert!(storage.delete_eval_case(case.id)?);
        assert!(storage.eval_cases()?.is_empty());
        assert!(storage.add_eval_case("", "x", "en", "").is_err());
        Ok(())
    }

    #[test]
    fn annotations_and_observability_are_local() -> Result<()> {
        let storage = open()?;
        storage.add_annotation("q", Some(3), "a.md", "GOOD", "useful")?;
        storage.add_annotation("q", None, "b.md", "bad", "noise")?;
        assert!(storage.add_annotation("q", None, "", "maybe", "").is_err());
        let annotations = storage.annotations(Some("q"))?;
        assert_eq!(annotations.len(), 2);
        assert_eq!(annotations[0].verdict, "bad");

        storage.record_query_event(10.0, 3, 0, "hybrid")?;
        storage.record_query_event(20.0, 0, 1, "hybrid")?;
        let obs = storage.observability()?;
        assert_eq!(obs.queries, 2);
        assert_eq!(obs.avg_latency_ms, 15.0);
        assert_eq!(obs.hit_rate, 0.5);
        assert_eq!(obs.fallback_rate, 0.5);
        assert_eq!(obs.good_annotations, 1);
        assert_eq!(obs.bad_annotations, 1);
        Ok(())
    }

    #[test]
    fn embedding_cache_is_content_addressed() -> Result<()> {
        let storage = open()?;
        let vector = vec![0.1_f32, 0.2, 0.3];
        assert!(storage.cached_embedding("hello", "model-a")?.is_none());
        storage.cache_embedding("hello", "model-a", &vector)?;
        let hit = storage.cached_embedding("hello", "model-a")?;
        assert_eq!(hit, Some(vector));
        assert!(storage.cached_embedding("hello", "model-b")?.is_none());
        assert!(storage.cached_embedding("hello!", "model-a")?.is_none());
        assert_eq!(storage.cached_embedding_count()?, 1);
        assert_ne!(
            embedding_cache_key("hello", "model-a"),
            embedding_cache_key("hello", "model-b")
        );
        Ok(())
    }

    #[test]
    fn public_chunks_exclude_private_content_and_keep_vectors() -> Result<()> {
        let storage = open()?;
        let mut public = chunk("public info", json!({}));
        public.seq = 0;
        let mut private = chunk("SECRET_TOKEN", json!({ "visibility": "private" }));
        private.seq = 1;
        storage.add_document(
            "mixed.md",
            DocKind::Markdown,
            "public info SECRET_TOKEN",
            &[public, private],
        )?;
        let pairs = storage.missing_embedding_chunk_ids("test-model", 100)?;
        for (index, (id, _content)) in pairs.iter().enumerate() {
            storage.set_embedding(*id, "test-model", &[1.0, index as f32, 0.5])?;
        }
        let exported = storage.public_chunks()?;
        assert_eq!(exported.len(), 1);
        assert_eq!(exported[0].content, "public info");
        assert!(exported[0].vector.is_some());
        assert_eq!(exported[0].model.as_deref(), Some("test-model"));
        assert!(
            !exported
                .iter()
                .any(|item| item.content.contains("SECRET_TOKEN"))
        );
        Ok(())
    }

    #[test]
    fn migration_copies_legacy_bundle_without_losing_rows() -> Result<()> {
        let dir = tempfile::tempdir().map_err(KivaraError::Io)?;
        // tempfile::TempDir::into_path is not used; keep the guard alive.
        let legacy = dir.path().join("legacy.kivra");
        {
            let storage = Storage::open(&legacy)?;
            storage.add_document(
                "a.md",
                DocKind::Markdown,
                "persisted text",
                &[chunk("persisted text", json!({}))],
            )?;
        }
        let outcome = migrate_bundle(&legacy)?;
        let target = match outcome {
            MigrationOutcome::Migrated { target, .. } => target,
            MigrationOutcome::AlreadyCurrent { .. } => {
                return Err(KivaraError::Storage(StorageError::Migration(
                    "expected a migration".into(),
                )));
            }
        };
        assert!(target.exists());
        let migrated = Storage::open(&target)?;
        assert_eq!(migrated.document_chunks("a.md")?.len(), 1);
        assert_eq!(migrated.stats()?.schema_version, SCHEMA_VERSION);
        // A .kiv path with an existing .kivra sibling resolves transparently.
        let resolved = Storage::open(dir.path().join("legacy.kiv"))?;
        assert_eq!(resolved.document_chunks("a.md")?.len(), 1);
        Ok(())
    }

    #[test]
    fn diff_bundle_files_compares_two_files() -> Result<()> {
        let dir = tempfile::tempdir().map_err(KivaraError::Io)?;
        let a = dir.path().join("a.kiv");
        let b = dir.path().join("b.kiv");
        {
            let storage = Storage::open(&a)?;
            storage.add_document("x.md", DocKind::Markdown, "one", &[chunk("one", json!({}))])?;
        }
        {
            let storage = Storage::open(&b)?;
            storage.add_document("x.md", DocKind::Markdown, "two", &[chunk("two", json!({}))])?;
            storage.add_document(
                "y.md",
                DocKind::Markdown,
                "three",
                &[chunk("three", json!({}))],
            )?;
        }
        let diff = diff_bundle_files(&a, &b)?;
        assert_eq!(diff.modified_documents, vec!["default::x.md"]);
        assert_eq!(diff.added_documents, vec!["default::y.md"]);
        Ok(())
    }
}
