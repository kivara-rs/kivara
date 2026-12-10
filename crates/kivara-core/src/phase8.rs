//! Schema v6 storage services: unified multimodal assets, language tuning
//! packages, agentic episodic memory, adaptive index pruning and weighted
//! language-aware hybrid retrieval.
//!
//! All methods are additive on top of [`Storage`]: they only touch the v6
//! tables created by the additive migration, so v1–v5 bundles open and keep
//! working unchanged.

use std::collections::BTreeSet;

use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Result, StorageError};
use crate::lang_sandbox::{
    LanguageStats, TuningPackage, detect_script, language_stats as summarize_languages, tokenize,
};
use crate::media::{
    MediaAsset, MediaFilter, MediaHit, MediaLimits, MediaMetadata, MediaType, build_media_asset,
};
use crate::memory::{
    ConsolidationOutcome, MAX_EPISODES, MemoryEntry, PruneCandidate, PruneOutcome, PrunePolicy,
    PrunePreview, ScoredEpisode, approval_token, plan_prune,
};
use crate::search::{DEFAULT_RRF_K, SearchHit, SearchSource};
use crate::storage::{Storage, decode_f32, encode_f32, unix_now};

/// Maximum media rows scanned by one cross-modal query.
const MAX_MEDIA_SCAN: i64 = 50_000;

/// Maximum chunks scanned when building a pruning preview.
const MAX_PRUNE_SCAN: i64 = 100_000;

/// Maximum chunk texts inspected by `language_stats`.
const MAX_LANG_SCAN: i64 = 50_000;

/// Input for [`Storage::add_media`].
#[derive(Debug, Clone)]
pub struct MediaInput<'a> {
    /// File name (supplies the extension).
    pub name: &'a str,
    /// Raw asset bytes.
    pub bytes: &'a [u8],
    /// Caption/transcript used for cross-modal retrieval.
    pub caption: &'a str,
    /// Logical collection.
    pub collection: &'a str,
    /// `public` or `private`.
    pub visibility: &'a str,
    /// Security bounds applied before storage.
    pub limits: MediaLimits,
}

/// Summary row of one stored media asset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaRecord {
    /// Row id.
    pub id: i64,
    /// Caller-supplied path key.
    pub document_path: String,
    /// Logical collection.
    pub collection: String,
    /// Structured metadata.
    pub metadata: MediaMetadata,
    /// BLAKE3 hash of the raw bytes.
    pub content_hash: String,
    /// Stored (compressed) payload size.
    pub stored_bytes: i64,
    /// Embedding model that produced the vector.
    pub model: String,
    /// Chunk-level visibility.
    pub visibility: String,
    /// Creation time (unix seconds).
    pub created_at: i64,
    /// Whether a shared-space vector is stored.
    pub has_vector: bool,
}

/// Full media asset including the compressed payload and thumbnail.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaDetail {
    /// Summary row.
    pub record: MediaRecord,
    /// Compressed asset, thumbnail and metadata.
    pub asset: MediaAsset,
    /// Shared-space vector, when one has been stored.
    pub vector: Option<Vec<f32>>,
}

/// Aggregate counters for the multimodal layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaStats {
    /// Total assets.
    pub total: i64,
    /// Images.
    pub images: i64,
    /// Audio assets.
    pub audio: i64,
    /// Video assets.
    pub video: i64,
    /// Private assets.
    pub private: i64,
    /// Assets with a stored vector.
    pub vectors: i64,
    /// Sum of stored payload bytes.
    pub stored_bytes: i64,
}

/// Combined multimodal and multilingual counters, exposed to the Studio UI and bindings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Phase8Stats {
    /// Multimodal asset counters.
    pub media: MediaStats,
    /// Number of stored language tuning packages.
    pub tuning_packs: i64,
    /// Number of episodic memory entries.
    pub episodes: i64,
    /// Number of pruning audit records.
    pub prune_operations: i64,
}

fn invalid(message: impl Into<String>) -> crate::error::KivaraError {
    crate::error::KivaraError::Storage(StorageError::InvalidBundleState(message.into()))
}

fn media_type_of(name: &str) -> Result<MediaType> {
    MediaType::parse(name).ok_or_else(|| invalid(format!("unknown stored media_type `{name}`")))
}

fn opt_u64(value: Option<i64>) -> Option<u64> {
    value.and_then(|number| u64::try_from(number).ok())
}

fn opt_u32(value: Option<i64>) -> Option<u32> {
    value.and_then(|number| u32::try_from(number).ok())
}

fn term_set(text: &str) -> BTreeSet<String> {
    tokenize(text, detect_script(text), &[])
        .into_iter()
        .collect()
}

fn overlap(left: &BTreeSet<String>, right: &BTreeSet<String>) -> f32 {
    if left.is_empty() || right.is_empty() {
        return 0.0;
    }
    let intersection = left.intersection(right).count();
    let union = left.len() + right.len() - intersection;
    if union == 0 {
        0.0
    } else {
        intersection as f32 / union as f32
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(left, right)| left * right).sum();
    let norm_a = a.iter().map(|value| value * value).sum::<f32>().sqrt();
    let norm_b = b.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        (dot / (norm_a * norm_b)).clamp(-1.0, 1.0)
    }
}

impl Storage {
    // -----------------------------------------------------------------------
    // Unified multimodal assets
    // -----------------------------------------------------------------------

    /// Probes, compresses and stores one media asset (idempotent per
    /// `(collection, document_path)`).
    ///
    /// # Errors
    /// Fails on unsupported/malformed media, bound violations or SQLite errors.
    pub fn add_media(&self, input: &MediaInput<'_>) -> Result<i64> {
        if input.visibility != "public" && input.visibility != "private" {
            return Err(invalid("visibility must be `public` or `private`"));
        }
        let asset = build_media_asset(input.name, input.bytes, input.caption, &input.limits)?;
        let collection = if input.collection.trim().is_empty() {
            "default"
        } else {
            input.collection
        };
        let metadata = &asset.metadata;
        let now = unix_now();
        let conn = self.conn().lock();
        let existing: Option<i64> = conn
            .query_row(
                "SELECT id FROM media_assets WHERE collection = ?1 AND document_path = ?2",
                params![collection, input.name],
                |row| row.get(0),
            )
            .optional()?;
        let id = match existing {
            Some(id) => {
                conn.execute(
                    "UPDATE media_assets SET media_type=?2, mime=?3, byte_size=?4, \
                     stored_bytes=?5, compression=?6, content_hash=?7, duration_ms=?8, \
                     width=?9, height=?10, segments=?11, caption=?12, thumbnail=?13, \
                     payload=?14, model='', dim=0, vector=NULL, visibility=?15, created_at=?16 \
                     WHERE id=?1",
                    params![
                        id,
                        metadata.media_type.as_str(),
                        metadata.mime,
                        metadata.byte_size as i64,
                        asset.stored_bytes as i64,
                        asset.compression,
                        asset.content_hash,
                        metadata.duration_ms.map(|value| value as i64),
                        metadata.width.map(i64::from),
                        metadata.height.map(i64::from),
                        i64::from(metadata.segments),
                        metadata.caption,
                        asset.thumbnail,
                        asset.payload,
                        input.visibility,
                        now,
                    ],
                )?;
                id
            }
            None => {
                conn.execute(
                    "INSERT INTO media_assets \
                     (document_path, collection, media_type, mime, byte_size, stored_bytes, \
                      compression, content_hash, duration_ms, width, height, segments, caption, \
                      thumbnail, payload, model, dim, vector, visibility, created_at) \
                     VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20)",
                    params![
                        input.name,
                        collection,
                        metadata.media_type.as_str(),
                        metadata.mime,
                        metadata.byte_size as i64,
                        asset.stored_bytes as i64,
                        asset.compression,
                        asset.content_hash,
                        metadata.duration_ms.map(|value| value as i64),
                        metadata.width.map(i64::from),
                        metadata.height.map(i64::from),
                        i64::from(metadata.segments),
                        metadata.caption,
                        asset.thumbnail,
                        asset.payload,
                        "",
                        0i64,
                        None::<Vec<u8>>,
                        input.visibility,
                        now,
                    ],
                )?;
                conn.last_insert_rowid()
            }
        };
        Ok(id)
    }

    /// Loads one media asset including its compressed payload.
    ///
    /// # Errors
    /// Fails on SQLite errors or a malformed stored row.
    pub fn media(&self, id: i64) -> Result<Option<MediaDetail>> {
        let conn = self.conn().lock();
        let row = conn
            .query_row(
                "SELECT id, document_path, collection, media_type, mime, byte_size, \
                        duration_ms, width, height, segments, caption, thumbnail, payload, \
                        content_hash, stored_bytes, compression, model, dim, vector, \
                        visibility, created_at \
                 FROM media_assets WHERE id = ?1",
                params![id],
                |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, String>(4)?,
                        row.get::<_, i64>(5)?,
                        row.get::<_, Option<i64>>(6)?,
                        row.get::<_, Option<i64>>(7)?,
                        row.get::<_, Option<i64>>(8)?,
                        row.get::<_, i64>(9)?,
                        row.get::<_, String>(10)?,
                        row.get::<_, Option<Vec<u8>>>(11)?,
                        row.get::<_, Vec<u8>>(12)?,
                        row.get::<_, String>(13)?,
                        row.get::<_, i64>(14)?,
                        row.get::<_, String>(15)?,
                        row.get::<_, String>(16)?,
                        row.get::<_, i64>(17)?,
                        row.get::<_, Option<Vec<u8>>>(18)?,
                        row.get::<_, String>(19)?,
                        row.get::<_, i64>(20)?,
                    ))
                },
            )
            .optional()?;
        let Some(row) = row else {
            return Ok(None);
        };
        let metadata = MediaMetadata {
            media_type: media_type_of(&row.3)?,
            mime: row.4.clone(),
            byte_size: u64::try_from(row.5).unwrap_or(0),
            duration_ms: opt_u64(row.6),
            width: opt_u32(row.7),
            height: opt_u32(row.8),
            caption: row.10.clone(),
            segments: u32::try_from(row.9).unwrap_or(0),
        };
        let asset = MediaAsset {
            metadata: metadata.clone(),
            content_hash: row.13.clone(),
            stored_bytes: usize::try_from(row.14).unwrap_or(0),
            compression: row.15.clone(),
            thumbnail: row.11.clone().unwrap_or_default(),
            payload: row.12.clone(),
        };
        let vector = match row.18 {
            Some(blob) => Some(decode_f32(&blob)?),
            None => None,
        };
        Ok(Some(MediaDetail {
            record: MediaRecord {
                id: row.0,
                document_path: row.1.clone(),
                collection: row.2.clone(),
                metadata,
                content_hash: row.13.clone(),
                stored_bytes: row.14,
                model: row.16.clone(),
                visibility: row.19.clone(),
                created_at: row.20,
                has_vector: vector.is_some(),
            },
            asset,
            vector,
        }))
    }

    /// Loads a media asset by `(collection, document_path)`.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn media_by_path(&self, document_path: &str) -> Result<Option<MediaDetail>> {
        let conn = self.conn().lock();
        let id: Option<i64> = conn
            .query_row(
                "SELECT id FROM media_assets WHERE document_path = ?1 ORDER BY id LIMIT 1",
                params![document_path],
                |row| row.get(0),
            )
            .optional()?;
        drop(conn);
        match id {
            Some(id) => self.media(id),
            None => Ok(None),
        }
    }

    /// Lists media assets matching a filter.
    ///
    /// # Errors
    /// Fails on an invalid filter or SQLite errors.
    pub fn list_media(&self, filter: &MediaFilter, limit: usize) -> Result<Vec<MediaRecord>> {
        filter.validate()?;
        let limit = limit.clamp(1, 10_000) as i64;
        let conn = self.conn().lock();
        let mut stmt = conn.prepare(
            "SELECT id, document_path, collection, media_type, mime, byte_size, \
                    duration_ms, width, height, segments, caption, content_hash, \
                    stored_bytes, model, visibility, created_at, (vector IS NOT NULL) \
             FROM media_assets ORDER BY id LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, i64>(5)?,
                row.get::<_, Option<i64>>(6)?,
                row.get::<_, Option<i64>>(7)?,
                row.get::<_, Option<i64>>(8)?,
                row.get::<_, i64>(9)?,
                row.get::<_, String>(10)?,
                row.get::<_, String>(11)?,
                row.get::<_, i64>(12)?,
                row.get::<_, String>(13)?,
                row.get::<_, String>(14)?,
                row.get::<_, i64>(15)?,
                row.get::<_, bool>(16)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let row = row?;
            let metadata = MediaMetadata {
                media_type: media_type_of(&row.3)?,
                mime: row.4.clone(),
                byte_size: u64::try_from(row.5).unwrap_or(0),
                duration_ms: opt_u64(row.6),
                width: opt_u32(row.7),
                height: opt_u32(row.8),
                caption: row.10.clone(),
                segments: u32::try_from(row.9).unwrap_or(0),
            };
            if let Some(collection) = &filter.collection
                && collection != &row.2
            {
                continue;
            }
            if !filter.matches(&metadata, &row.14) {
                continue;
            }
            out.push(MediaRecord {
                id: row.0,
                document_path: row.1.clone(),
                collection: row.2.clone(),
                metadata,
                content_hash: row.11.clone(),
                stored_bytes: row.12,
                model: row.13.clone(),
                visibility: row.14.clone(),
                created_at: row.15,
                has_vector: row.16,
            });
        }
        Ok(out)
    }

    /// Stores the shared-space vector for one media asset.
    ///
    /// # Errors
    /// Fails on an empty/non-finite vector or SQLite errors.
    pub fn set_media_vector(&self, id: i64, model: &str, vector: &[f32]) -> Result<bool> {
        if vector.is_empty() || vector.iter().any(|value| !value.is_finite()) {
            return Err(invalid("media vector must be non-empty and finite"));
        }
        let conn = self.conn().lock();
        let updated = conn.execute(
            "UPDATE media_assets SET model=?2, dim=?3, vector=?4 WHERE id=?1",
            params![id, model, vector.len() as i64, encode_f32(vector)],
        )?;
        Ok(updated > 0)
    }

    /// Changes a media asset's visibility.
    ///
    /// # Errors
    /// Fails on an invalid visibility or SQLite errors.
    pub fn set_media_visibility(&self, id: i64, visibility: &str) -> Result<bool> {
        if visibility != "public" && visibility != "private" {
            return Err(invalid("visibility must be `public` or `private`"));
        }
        let conn = self.conn().lock();
        let updated = conn.execute(
            "UPDATE media_assets SET visibility=?2 WHERE id=?1",
            params![id, visibility],
        )?;
        Ok(updated > 0)
    }

    /// Deletes one media asset.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn delete_media(&self, id: i64) -> Result<bool> {
        let conn = self.conn().lock();
        let removed = conn.execute("DELETE FROM media_assets WHERE id=?1", params![id])?;
        Ok(removed > 0)
    }

    /// Cross-modal retrieval: `text → image`, `image → text`, `audio → text`.
    ///
    /// A shared-space query vector and/or a caption query can be supplied.
    /// Results are filtered by media type, duration, resolution and size before
    /// scoring, so privacy (`public_only`) is enforced at the SQL boundary too.
    ///
    /// # Errors
    /// Fails on an invalid filter or SQLite errors.
    pub fn search_cross_modal(
        &self,
        query_vector: Option<&[f32]>,
        caption_query: Option<&str>,
        filter: &MediaFilter,
        limit: usize,
    ) -> Result<Vec<MediaHit>> {
        filter.validate()?;
        if query_vector.is_none() && caption_query.is_none() {
            return Ok(Vec::new());
        }
        let query_terms = caption_query.map(term_set);
        let conn = self.conn().lock();
        let mut stmt = conn.prepare(
            "SELECT id, document_path, collection, media_type, mime, byte_size, \
                    duration_ms, width, height, segments, caption, thumbnail, \
                    dim, vector, visibility \
             FROM media_assets ORDER BY id LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![MAX_MEDIA_SCAN], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, i64>(5)?,
                row.get::<_, Option<i64>>(6)?,
                row.get::<_, Option<i64>>(7)?,
                row.get::<_, Option<i64>>(8)?,
                row.get::<_, i64>(9)?,
                row.get::<_, String>(10)?,
                row.get::<_, Vec<u8>>(11)?,
                row.get::<_, i64>(12)?,
                row.get::<_, Option<Vec<u8>>>(13)?,
                row.get::<_, String>(14)?,
            ))
        })?;
        let mut hits = Vec::new();
        for row in rows {
            let row = row?;
            let metadata = MediaMetadata {
                media_type: media_type_of(&row.3)?,
                mime: row.4.clone(),
                byte_size: u64::try_from(row.5).unwrap_or(0),
                duration_ms: opt_u64(row.6),
                width: opt_u32(row.7),
                height: opt_u32(row.8),
                caption: row.10.clone(),
                segments: u32::try_from(row.9).unwrap_or(0),
            };
            if let Some(collection) = &filter.collection
                && collection != &row.2
            {
                continue;
            }
            if !filter.matches(&metadata, &row.14) {
                continue;
            }
            let vector_score = match (query_vector, &row.13) {
                (Some(query), Some(blob)) if query.len() == row.12 as usize => {
                    match decode_f32(blob) {
                        Ok(stored) => cosine(query, &stored),
                        Err(_) => 0.0,
                    }
                }
                _ => 0.0,
            };
            let caption_score = match &query_terms {
                Some(terms) => overlap(terms, &term_set(&metadata.caption)),
                None => 0.0,
            };
            let (score, lane) = match (query_vector.is_some(), caption_query.is_some()) {
                (true, true) => (
                    0.65 * vector_score + 0.35 * caption_score,
                    "hybrid".to_string(),
                ),
                (true, false) => (vector_score, "vector".to_string()),
                (false, true) => (caption_score, "caption".to_string()),
                (false, false) => (0.0, "none".to_string()),
            };
            hits.push(MediaHit {
                id: row.0,
                document_path: row.1.clone(),
                collection: row.2.clone(),
                metadata,
                score,
                lane,
                thumbnail: row.11.clone(),
            });
        }
        drop(stmt);
        drop(conn);
        hits.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.id.cmp(&right.id))
        });
        hits.truncate(limit.clamp(1, 10_000));
        Ok(hits)
    }

    /// Aggregate counters for the multimodal layer.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn media_stats(&self) -> Result<MediaStats> {
        let conn = self.conn().lock();
        let row = conn.query_row(
            "SELECT COUNT(*), \
                    COALESCE(SUM(CASE WHEN media_type='image' THEN 1 ELSE 0 END), 0), \
                    COALESCE(SUM(CASE WHEN media_type='audio' THEN 1 ELSE 0 END), 0), \
                    COALESCE(SUM(CASE WHEN media_type='video' THEN 1 ELSE 0 END), 0), \
                    COALESCE(SUM(CASE WHEN visibility='private' THEN 1 ELSE 0 END), 0), \
                    COALESCE(SUM(CASE WHEN vector IS NOT NULL THEN 1 ELSE 0 END), 0), \
                    COALESCE(SUM(stored_bytes), 0) \
             FROM media_assets",
            [],
            |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, i64>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, i64>(5)?,
                    row.get::<_, i64>(6)?,
                ))
            },
        )?;
        Ok(MediaStats {
            total: row.0,
            images: row.1,
            audio: row.2,
            video: row.3,
            private: row.4,
            vectors: row.5,
            stored_bytes: row.6,
        })
    }

    // -----------------------------------------------------------------------
    // Language tuning packages
    // -----------------------------------------------------------------------

    /// Stores (or replaces) a language tuning package.
    ///
    /// # Errors
    /// Fails on an invalid package or SQLite errors.
    pub fn set_tuning_pack(&self, package: &TuningPackage) -> Result<()> {
        package.validate()?;
        let payload = package.to_json()?;
        let conn = self.conn().lock();
        conn.execute(
            "INSERT INTO language_tuning (language, script, payload, updated_at) \
             VALUES (?1, ?2, ?3, ?4) \
             ON CONFLICT(language) DO UPDATE SET \
               script=excluded.script, payload=excluded.payload, updated_at=excluded.updated_at",
            params![
                package.language.as_str(),
                package.script.as_str(),
                payload,
                unix_now()
            ],
        )?;
        Ok(())
    }

    /// Loads a stored tuning package.
    ///
    /// # Errors
    /// Fails on SQLite errors or a corrupt stored payload.
    pub fn tuning_pack(&self, language: &str) -> Result<Option<TuningPackage>> {
        let conn = self.conn().lock();
        let payload: Option<String> = conn
            .query_row(
                "SELECT payload FROM language_tuning WHERE language = ?1",
                params![language],
                |row| row.get(0),
            )
            .optional()?;
        drop(conn);
        match payload {
            Some(text) => Ok(Some(TuningPackage::from_json(&text)?)),
            None => Ok(None),
        }
    }

    /// Lists stored tuning package language codes.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn list_tuning_packs(&self) -> Result<Vec<String>> {
        let conn = self.conn().lock();
        let mut stmt = conn.prepare("SELECT language FROM language_tuning ORDER BY language")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Deletes a tuning package.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn delete_tuning_pack(&self, language: &str) -> Result<bool> {
        let conn = self.conn().lock();
        let removed = conn.execute(
            "DELETE FROM language_tuning WHERE language = ?1",
            params![language],
        )?;
        Ok(removed > 0)
    }

    /// Detects scripts/languages over a bounded sample of chunk text.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn language_stats(&self, limit: usize) -> Result<LanguageStats> {
        let limit = limit.clamp(1, MAX_LANG_SCAN as usize) as i64;
        let conn = self.conn().lock();
        let mut stmt = conn.prepare("SELECT content FROM chunks LIMIT ?1")?;
        let rows = stmt.query_map(params![limit], |row| row.get::<_, String>(0))?;
        let mut texts = Vec::new();
        for row in rows {
            texts.push(row?);
        }
        drop(stmt);
        drop(conn);
        let borrowed: Vec<&str> = texts.iter().map(String::as_str).collect();
        Ok(summarize_languages(&borrowed))
    }

    /// Weighted language-aware hybrid retrieval (schema v6).
    ///
    /// Fuses the language-normalized lexical lane, the dense vector lane and
    /// the graph-boosted lane with a [`TuningPackage`]'s weights.
    ///
    /// # Errors
    /// Fails on SQLite errors or retrieval errors.
    pub fn search_hybrid_lang(
        &self,
        query: &str,
        vector: Option<&[f32]>,
        limit: usize,
        package: &TuningPackage,
    ) -> Result<Vec<SearchHit>> {
        let fetch = limit.clamp(1, 10_000).saturating_mul(4).max(32);
        let lexical = self.search_lexical_lang(query, fetch, Some(package))?;
        let vector_hits = match vector {
            Some(values) => self.search_vector(values, fetch, None)?,
            None => Vec::new(),
        };
        let graph = self.search_hybrid_with_boost(query, vector, fetch, None, true)?;
        let mut scores: std::collections::BTreeMap<i64, f64> = std::collections::BTreeMap::new();
        let mut hits: std::collections::BTreeMap<i64, SearchHit> =
            std::collections::BTreeMap::new();
        let lanes = [
            (package.bm25_weight, &lexical),
            (package.vector_weight, &vector_hits),
            (package.graph_weight, &graph),
        ];
        for (weight, list) in lanes {
            for (rank, hit) in list.iter().enumerate() {
                let contribution = weight / (DEFAULT_RRF_K + rank as f64 + 1.0);
                *scores.entry(hit.chunk_id).or_insert(0.0) += contribution;
                hits.entry(hit.chunk_id).or_insert_with(|| hit.clone());
            }
        }
        let mut out: Vec<SearchHit> = hits
            .into_values()
            .map(|mut hit| {
                hit.score = *scores.get(&hit.chunk_id).unwrap_or(&0.0) as f32;
                hit.source = SearchSource::Hybrid;
                hit
            })
            .collect();
        out.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.chunk_id.cmp(&right.chunk_id))
        });
        out.truncate(limit.clamp(1, 10_000));
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Agentic episodic memory
    // -----------------------------------------------------------------------

    /// Remembers one agent episode.
    ///
    /// # Errors
    /// Fails on invalid content or SQLite errors.
    pub fn remember_episode(
        &self,
        episode_id: &str,
        content: &str,
        importance: f64,
        decay_rate: f64,
        trust_level: f64,
    ) -> Result<i64> {
        let now = unix_now();
        let entry = MemoryEntry::new(
            0,
            episode_id,
            content,
            importance,
            decay_rate,
            trust_level,
            now,
        )?;
        let conn = self.conn().lock();
        conn.execute(
            "INSERT INTO memory_entries \
             (episode_id, content, importance, decay_rate, trust_level, created_at, \
              last_accessed, access_count, metadata) \
             VALUES (?1,?2,?3,?4,?5,?6,?7,0,'{}')",
            params![
                entry.episode_id,
                entry.content,
                entry.importance,
                entry.decay_rate,
                entry.trust_level,
                entry.created_at,
                entry.last_accessed,
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    /// Lists remembered episodes (most recent first).
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn episodes(&self, limit: usize) -> Result<Vec<MemoryEntry>> {
        let conn = self.conn().lock();
        let mut stmt = conn.prepare(
            "SELECT id, episode_id, content, importance, decay_rate, trust_level, \
                    created_at, last_accessed, access_count, metadata \
             FROM memory_entries ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit.clamp(1, 100_000) as i64], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, f64>(3)?,
                row.get::<_, f64>(4)?,
                row.get::<_, f64>(5)?,
                row.get::<_, i64>(6)?,
                row.get::<_, i64>(7)?,
                row.get::<_, i64>(8)?,
                row.get::<_, String>(9)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let row = row?;
            let metadata: Value = match serde_json::from_str(&row.9) {
                Ok(value) => value,
                Err(_) => Value::Null,
            };
            out.push(MemoryEntry {
                id: row.0,
                episode_id: row.1,
                content: row.2,
                importance: row.3,
                decay_rate: row.4,
                trust_level: row.5,
                created_at: row.6,
                last_accessed: row.7,
                access_count: u64::try_from(row.8).unwrap_or(0),
                metadata,
            });
        }
        Ok(out)
    }

    /// Recalls episodes by `recency × importance × trust × relevance`.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn recall_episodes(&self, query: &str, limit: usize) -> Result<Vec<ScoredEpisode>> {
        let now = unix_now();
        let query_terms = term_set(query);
        let mut scored: Vec<ScoredEpisode> = self
            .episodes(MAX_EPISODES.min(100_000))?
            .into_iter()
            .map(|entry| {
                let relevance = overlap(&query_terms, &term_set(&entry.content)) as f64;
                let score = entry.score(now, relevance);
                ScoredEpisode {
                    entry,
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
        scored.truncate(limit.clamp(1, 100_000));
        Ok(scored)
    }

    /// Marks an episode as accessed.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn touch_episode(&self, id: i64) -> Result<bool> {
        let conn = self.conn().lock();
        let updated = conn.execute(
            "UPDATE memory_entries SET access_count = access_count + 1, \
             last_accessed = ?2 WHERE id = ?1",
            params![id, unix_now()],
        )?;
        Ok(updated > 0)
    }

    /// Consolidates near-duplicate episodes inside the database.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn consolidate_episodes(&self, threshold: f64) -> Result<ConsolidationOutcome> {
        let now = unix_now();
        let entries = self.episodes(MAX_EPISODES)?;
        let mut removed = vec![false; entries.len()];
        let mut merged = 0usize;
        let mut conn = self.conn().lock();
        let tx = conn.transaction()?;
        for i in 0..entries.len() {
            if removed[i] {
                continue;
            }
            let left_terms = term_set(&entries[i].content);
            for j in (i + 1)..entries.len() {
                if removed[j] || entries[i].episode_id != entries[j].episode_id {
                    continue;
                }
                if overlap(&left_terms, &term_set(&entries[j].content)) < threshold as f32 {
                    continue;
                }
                let (keep, drop) = if entries[i].value(now) >= entries[j].value(now) {
                    (i, j)
                } else {
                    (j, i)
                };
                tx.execute(
                    "UPDATE memory_entries SET \
                     importance = MAX(importance, ?2), access_count = access_count + ?3, \
                     last_accessed = MAX(last_accessed, ?4) WHERE id = ?1",
                    params![
                        entries[keep].id,
                        entries[drop].importance,
                        entries[drop].access_count as i64,
                        entries[drop].last_accessed,
                    ],
                )?;
                tx.execute(
                    "DELETE FROM memory_entries WHERE id = ?1",
                    params![entries[drop].id],
                )?;
                removed[drop] = true;
                merged += 1;
                if drop == i {
                    break;
                }
            }
        }
        tx.commit()?;
        Ok(ConsolidationOutcome {
            remaining: entries.len() - merged,
            merged,
        })
    }

    // -----------------------------------------------------------------------
    // Adaptive index pruning (dry-run preview + approval-gated execution)
    // -----------------------------------------------------------------------

    fn prune_candidates(&self, policy: &PrunePolicy) -> Result<Vec<PruneCandidate>> {
        let conn = self.conn().lock();
        let mut stmt = conn.prepare(
            "SELECT c.id, c.content, c.char_len, \
                    (SELECT COUNT(*) FROM embeddings e WHERE e.chunk_id = c.id) \
             FROM chunks c ORDER BY c.id LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![MAX_PRUNE_SCAN], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, i64>(3)?,
            ))
        })?;
        let mut seen = BTreeSet::new();
        let mut candidates = Vec::new();
        for row in rows {
            let (chunk_id, content, char_len, embeddings) = row?;
            let digest = blake3::hash(content.as_bytes()).to_hex().to_string();
            let mut value = 1.0f64;
            let mut reason = String::new();
            if policy.include_duplicates && !seen.insert(digest) {
                value = value.min(0.2);
                reason = "duplicate content".to_string();
            }
            if policy.include_unembedded && embeddings == 0 {
                value = value.min(0.1);
                reason = "no dense embedding".to_string();
            }
            if char_len >= 0 && char_len < policy.max_short_char_len as i64 {
                value = value.min(0.3);
                reason = "short chunk".to_string();
            }
            if reason.is_empty() {
                continue;
            }
            candidates.push(PruneCandidate {
                chunk_id,
                reason,
                value,
                byte_size: char_len,
            });
        }
        Ok(candidates)
    }

    /// Produces a **dry-run** pruning preview. Nothing is deleted.
    ///
    /// The returned [`PrunePreview::approval_token`] must be passed to
    /// [`Self::prune_apply`] to actually remove the chunks.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn prune_preview(&self, policy: &PrunePolicy) -> Result<PrunePreview> {
        let now = unix_now();
        let all = self.prune_candidates(policy)?;
        let total = all.len();
        let selected = plan_prune(&all, policy);
        let ids: Vec<i64> = selected
            .iter()
            .map(|candidate| candidate.chunk_id)
            .collect();
        let token = approval_token(&ids, now);
        let estimated_reclaimed_bytes = selected.iter().map(|candidate| candidate.byte_size).sum();
        let detail = format!(
            "{token}:{}",
            ids.iter().map(i64::to_string).collect::<Vec<_>>().join(",")
        );
        let conn = self.conn().lock();
        conn.execute(
            "INSERT INTO prune_operations (created_at, dry_run, candidates, removed, detail) \
             VALUES (?1, 1, ?2, 0, ?3)",
            params![now, selected.len() as i64, detail],
        )?;
        Ok(PrunePreview {
            candidates: selected,
            total,
            estimated_reclaimed_bytes,
            approval_token: token,
            requires_approval: true,
            created_at: now,
        })
    }

    /// Executes a previously previewed prune, but only with its exact token.
    ///
    /// # Errors
    /// Fails when the token is unknown, malformed, already consumed, or the
    /// recorded preview no longer matches.
    pub fn prune_apply(&self, token: &str) -> Result<PruneOutcome> {
        let mut conn = self.conn().lock();
        let row: Option<(i64, i64, String)> = conn
            .query_row(
                "SELECT id, created_at, detail FROM prune_operations \
                 WHERE dry_run = 1 AND detail LIKE ?1 ORDER BY id DESC LIMIT 1",
                params![format!("{token}:%")],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;
        let Some((preview_id, created_at, detail)) = row else {
            return Err(invalid("unknown or already-consumed prune approval token"));
        };
        let encoded = detail
            .strip_prefix(&format!("{token}:"))
            .ok_or_else(|| invalid("malformed prune preview record"))?;
        let mut ids = Vec::new();
        for part in encoded.split(',') {
            if part.is_empty() {
                continue;
            }
            let id: i64 = part
                .parse()
                .map_err(|_| invalid("malformed prune candidate id"))?;
            ids.push(id);
        }
        if approval_token(&ids, created_at) != token {
            return Err(invalid("prune approval token does not match preview"));
        }
        let tx = conn.transaction()?;
        let mut removed = 0usize;
        let mut reclaimed = 0i64;
        for id in &ids {
            let bytes: Option<i64> = tx
                .query_row(
                    "SELECT char_len FROM chunks WHERE id = ?1",
                    params![id],
                    |row| row.get(0),
                )
                .optional()?;
            if let Some(bytes) = bytes {
                reclaimed += bytes;
            }
            removed += tx.execute("DELETE FROM chunks WHERE id = ?1", params![id])?;
        }
        tx.execute(
            "DELETE FROM prune_operations WHERE id = ?1",
            params![preview_id],
        )?;
        tx.execute(
            "INSERT INTO prune_operations (created_at, dry_run, candidates, removed, detail) \
             VALUES (?1, 0, ?2, ?3, ?4)",
            params![unix_now(), ids.len() as i64, removed as i64, detail],
        )?;
        tx.commit()?;
        drop(conn);
        self.invalidate_index();
        Ok(PruneOutcome {
            removed,
            reclaimed_bytes: reclaimed,
            token: token.to_string(),
        })
    }

    /// Combined multimodal and multilingual counters for the Studio UI and bindings.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn phase8_stats(&self) -> Result<Phase8Stats> {
        let media = self.media_stats()?;
        let conn = self.conn().lock();
        let row = conn.query_row(
            "SELECT (SELECT COUNT(*) FROM language_tuning), \
                    (SELECT COUNT(*) FROM memory_entries), \
                    (SELECT COUNT(*) FROM prune_operations)",
            [],
            |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            },
        )?;
        Ok(Phase8Stats {
            media,
            tuning_packs: row.0,
            episodes: row.1,
            prune_operations: row.2,
        })
    }
}
