//! # kivara (Node.js bindings)
//!
//! Native async access to the Kivara single-file embedded RAG engine via
//! [napi-rs](https://napi.rs). Every heavy operation (`add`, `query`,
//! `delete`, `save_index`) runs on the **libuv worker pool** through
//! `napi::Task`, so Node/Next.js event loops never block:
//!
//! ```js
//! const { Kivara } = require('kivara');
//! const db = new Kivara('knowledge.kiv');
//! await db.add('./docs', true);
//! const hits = await db.query('How do retries work?', 5);
//! console.log(hits[0].document, hits[0].hierarchy, hits[0].score);
//! ```
//!
//! Note on memory safety: the surrounding workspace forbids `unsafe` code;
//! this crate is the single deliberate exception because the `#[napi]` FFI
//! macro expansion emits `unsafe` N-API calls inside this crate. All engine
//! crates (`kivara-core`, `kivara-embed`) remain 100% unsafe-free.

use std::path::PathBuf;
use std::sync::Arc;

use kivara_core::KivaraError;
use kivara_core::pipeline::{self, BatchEmbedder};
use kivara_core::storage::Storage;
use kivara_embed::{
    EmbeddingProvider, HashingEmbedder, HashingMultimodalEmbedder, Modality, MultimodalEmbedder,
};
use napi::bindgen_prelude::AsyncTask;
use napi::{Error, Result, Status, Task};
use napi_derive::napi;

type CoreResult<T> = std::result::Result<T, KivaraError>;

fn map_error(error: KivaraError) -> Error {
    Error::new(Status::GenericFailure, format!("{error:#}"))
}

fn map_embed_error(error: kivara_embed::EmbedError) -> Error {
    map_error(KivaraError::External(format!("{error}")))
}

/// Bridges `kivara-embed` providers to the core pipeline's `BatchEmbedder`.
struct EmbedderAdapter(Arc<dyn EmbeddingProvider>);

impl BatchEmbedder for EmbedderAdapter {
    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    fn embed_batch(&self, inputs: &[&str]) -> CoreResult<Vec<Vec<f32>>> {
        self.0
            .embed(inputs)
            .map_err(|error| KivaraError::External(format!("{error}")))
    }
}

fn select_provider(model: Option<&str>) -> Result<Arc<dyn EmbeddingProvider>> {
    match model {
        Some("onnx") => {
            #[cfg(feature = "onnx")]
            {
                let provider = kivara_embed::FastEmbedProvider::new(
                    kivara_embed::FastEmbedProvider::DEFAULT_MODEL,
                )
                .map_err(map_embed_error)?;
                Ok(Arc::new(provider))
            }
            #[cfg(not(feature = "onnx"))]
            {
                Err(Error::new(
                    Status::GenericFailure,
                    "kivara-embed was built without the `onnx` feature; use the hashing model",
                ))
            }
        }
        _ => {
            let embedder =
                HashingEmbedder::new(HashingEmbedder::DEFAULT_DIM).map_err(map_embed_error)?;
            Ok(Arc::new(embedder))
        }
    }
}

/// Per-file ingestion outcome.
#[napi(object)]
pub struct FileOutcomeDto {
    pub path: String,
    /// `indexed`, `deduplicated` or `failed`.
    pub status: String,
    pub chunks: Option<f64>,
    pub reason: Option<String>,
}

/// Summary of one `add` call.
#[napi(object)]
pub struct AddSummary {
    pub indexed: f64,
    pub deduplicated: f64,
    pub failed: f64,
    pub vectors_persisted: f64,
    pub files: Vec<FileOutcomeDto>,
}

/// One retrieved chunk.
#[napi(object)]
pub struct SearchHitDto {
    pub document: String,
    pub hierarchy: String,
    pub score: f64,
    /// `hybrid`, `lexical`, `vector` or `graph`.
    pub source: String,
    pub seq: f64,
    pub chunk_id: f64,
    pub content: String,
}

/// One cross-modal media hit.
#[napi(object)]
pub struct MediaHitDto {
    pub id: f64,
    pub path: String,
    pub media_type: String,
    pub mime: String,
    pub caption: String,
    pub score: f64,
    pub lane: String,
}

/// Low-resource language/script statistics.
#[napi(object)]
pub struct LanguageStatsDto {
    pub chunks: f64,
    pub low_resource: f64,
    pub per_language: String,
    pub per_script: String,
    pub tuning_packs: f64,
}

/// One recalled agent episode.
#[napi(object)]
pub struct EpisodeDto {
    pub id: f64,
    pub episode: String,
    pub content: String,
    pub importance: f64,
    pub relevance: f64,
    pub score: f64,
}

/// Dry-run adaptive pruning preview.
#[napi(object)]
pub struct PrunePreviewDto {
    pub candidates: f64,
    pub total: f64,
    pub estimated_reclaimed_bytes: f64,
    pub approval_token: String,
    pub requires_approval: bool,
}

/// Aggregate index statistics.
#[napi(object)]
pub struct StatsDto {
    pub documents: f64,
    pub chunks: f64,
    pub embeddings: f64,
    pub entities: f64,
    pub total_chars: f64,
    pub schema_version: f64,
    pub file_bytes: Option<f64>,
}

fn file_outcome_to_dto(outcome: &pipeline::FileOutcome) -> FileOutcomeDto {
    let (status, chunks, reason) = match &outcome.status {
        pipeline::FileStatus::Indexed { chunks } => ("indexed", Some(*chunks as f64), None),
        pipeline::FileStatus::Deduplicated => ("deduplicated", None, None),
        pipeline::FileStatus::Failed { reason } => ("failed", None, Some(reason.clone())),
    };
    FileOutcomeDto {
        path: outcome.path.display().to_string(),
        status: status.to_string(),
        chunks,
        reason,
    }
}

// ---------------------------------------------------------------------------
// libuv worker tasks
// ---------------------------------------------------------------------------

pub struct AddTask {
    storage: Arc<Storage>,
    embedder: Arc<dyn EmbeddingProvider>,
    path: PathBuf,
    recursive: bool,
    collection: Option<String>,
}

impl Task for AddTask {
    type Output = pipeline::IngestSummary;
    type JsValue = AddSummary;

    fn compute(&mut self) -> Result<Self::Output> {
        pipeline::ingest_inputs(
            &self.storage,
            &EmbedderAdapter(Arc::clone(&self.embedder)),
            std::slice::from_ref(&self.path),
            self.recursive,
            |_| {},
            self.collection.as_deref(),
        )
        .map_err(map_error)
    }

    fn resolve(&mut self, _env: napi::Env, output: Self::Output) -> Result<Self::JsValue> {
        Ok(AddSummary {
            indexed: output.indexed as f64,
            deduplicated: output.deduplicated as f64,
            failed: output.failed as f64,
            vectors_persisted: output.vectors_persisted as f64,
            files: output.files.iter().map(file_outcome_to_dto).collect(),
        })
    }
}

pub struct QueryTask {
    storage: Arc<Storage>,
    embedder: Arc<dyn EmbeddingProvider>,
    query: String,
    top_k: usize,
    collection: Option<String>,
}

impl Task for QueryTask {
    type Output = Vec<kivara_core::SearchHit>;
    type JsValue = Vec<SearchHitDto>;

    fn compute(&mut self) -> Result<Self::Output> {
        let mut vectors = self
            .embedder
            .embed(&[self.query.as_str()])
            .map_err(|error| map_error(KivaraError::External(format!("{error}"))))?;
        let vector = vectors.pop();
        let filter = kivara_core::SearchFilter {
            document_path: None,
            collection: self.collection.clone(),
            metadata: None,
            embedding_model: Some(self.embedder.model_name().to_string()),
            metric: None,
        };
        self.storage
            .search_hybrid_with_boost(
                &self.query,
                vector.as_deref(),
                self.top_k,
                Some(&filter),
                true,
            )
            .map_err(map_error)
    }

    fn resolve(&mut self, _env: napi::Env, hits: Self::Output) -> Result<Self::JsValue> {
        Ok(hits
            .into_iter()
            .map(|hit| SearchHitDto {
                document: hit.document_path,
                hierarchy: hit.hierarchy_path,
                score: hit.score as f64,
                source: hit.source.as_str().to_string(),
                seq: hit.seq as f64,
                chunk_id: hit.chunk_id as f64,
                content: hit.content,
            })
            .collect())
    }
}

pub struct DeleteTask {
    storage: Arc<Storage>,
    path: String,
}

impl Task for DeleteTask {
    type Output = bool;
    type JsValue = bool;

    fn compute(&mut self) -> Result<Self::Output> {
        self.storage.delete_document(&self.path).map_err(map_error)
    }

    fn resolve(&mut self, _env: napi::Env, deleted: Self::Output) -> Result<Self::JsValue> {
        Ok(deleted)
    }
}

pub struct SaveIndexTask {
    storage: Arc<Storage>,
    model: String,
}

impl Task for SaveIndexTask {
    type Output = usize;
    type JsValue = f64;

    fn compute(&mut self) -> Result<Self::Output> {
        self.storage
            .persist_vector_index(&self.model)
            .map_err(map_error)
    }

    fn resolve(&mut self, _env: napi::Env, nodes: Self::Output) -> Result<Self::JsValue> {
        Ok(nodes as f64)
    }
}

// ---------------------------------------------------------------------------
// Public class
// ---------------------------------------------------------------------------

/// A single-file Kivara index handle. Heavy operations run on the libuv worker
/// pool and return Promises.
#[napi]
pub struct Kivara {
    storage: Arc<Storage>,
    embedder: Arc<dyn EmbeddingProvider>,
}

#[napi]
impl Kivara {
    /// Opens (or creates) a `.kiv` file.
    ///
    /// `model` defaults to the deterministic offline hashing embedder;
    /// `"onnx"` uses real local BGE embeddings (requires the ONNX runtime).
    #[napi(constructor)]
    pub fn open(path: String, model: Option<String>) -> Result<Self> {
        let storage = Arc::new(Storage::open(&path).map_err(map_error)?);
        let embedder = select_provider(model.as_deref())?;
        Ok(Self { storage, embedder })
    }

    /// Ingests a file or directory (chunk + embed + knowledge-graph links).
    #[napi(ts_return_type = "Promise<AddSummary>")]
    pub fn add(
        &self,
        path: String,
        recursive: Option<bool>,
        collection: Option<String>,
    ) -> Result<AsyncTask<AddTask>> {
        Ok(AsyncTask::new(AddTask {
            storage: Arc::clone(&self.storage),
            embedder: Arc::clone(&self.embedder),
            path: PathBuf::from(path),
            recursive: recursive.unwrap_or(false),
            collection,
        }))
    }

    /// Hybrid (BM25 + HNSW, RRF-fused, graph-boosted) search.
    #[napi(ts_return_type = "Promise<SearchHitDto[]>")]
    pub fn query(
        &self,
        query: String,
        top_k: Option<f64>,
        collection: Option<String>,
    ) -> Result<AsyncTask<QueryTask>> {
        let top_k = top_k.map_or(8usize, |value| value.clamp(1.0, 10_000.0) as usize);
        Ok(AsyncTask::new(QueryTask {
            storage: Arc::clone(&self.storage),
            embedder: Arc::clone(&self.embedder),
            query,
            top_k,
            collection,
        }))
    }

    /// Aggregate index statistics, optionally scoped to one collection.
    #[napi]
    pub fn stats(&self, collection: Option<String>) -> Result<StatsDto> {
        let stats = self
            .storage
            .stats_in_collection(collection.as_deref())
            .map_err(map_error)?;
        Ok(StatsDto {
            documents: stats.documents as f64,
            chunks: stats.chunks as f64,
            embeddings: stats.embeddings as f64,
            entities: stats.entities as f64,
            total_chars: stats.total_chars as f64,
            schema_version: stats.schema_version as f64,
            file_bytes: stats.file_bytes.map(|bytes| bytes as f64),
        })
    }

    /// Deletes a document and all derived artifacts.
    #[napi(ts_return_type = "Promise<boolean>")]
    pub fn delete(&self, path: String) -> Result<AsyncTask<DeleteTask>> {
        Ok(AsyncTask::new(DeleteTask {
            storage: Arc::clone(&self.storage),
            path,
        }))
    }

    /// Stores an image/audio/video asset with a caption (returns its id).
    #[napi]
    pub fn media_add(
        &self,
        path: String,
        caption: Option<String>,
        collection: Option<String>,
    ) -> Result<f64> {
        let caption = caption.unwrap_or_default();
        let collection = collection.unwrap_or_else(|| "default".to_string());
        let bytes = std::fs::read(&path)
            .map_err(|error| Error::new(Status::GenericFailure, format!("read {path}: {error}")))?;
        let name = std::path::Path::new(&path)
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or("asset");
        let input = kivara_core::MediaInput {
            name,
            bytes: &bytes,
            caption: &caption,
            collection: &collection,
            visibility: "public",
            limits: kivara_core::MediaLimits::default(),
        };
        let id = self.storage.add_media(&input).map_err(map_error)?;
        let detail = self.storage.media(id).map_err(map_error)?.ok_or_else(|| {
            Error::new(Status::GenericFailure, "media asset missing after insert")
        })?;
        let modality = match detail.record.metadata.media_type {
            kivara_core::MediaType::Image => Modality::Image,
            kivara_core::MediaType::Audio => Modality::Audio,
            kivara_core::MediaType::Video => Modality::Video,
        };
        let embedder = HashingMultimodalEmbedder::default();
        let vector = embedder
            .embed_media(modality, &bytes, &caption)
            .map_err(map_embed_error)?;
        self.storage
            .set_media_vector(id, embedder.model_name(), &vector)
            .map_err(map_error)?;
        Ok(id as f64)
    }

    /// Cross-modal search (text -> image/audio/video).
    #[napi]
    pub fn media_search(
        &self,
        query: String,
        top_k: Option<f64>,
        media_type: Option<String>,
    ) -> Result<Vec<MediaHitDto>> {
        let top_k = top_k.map_or(5usize, |value| value.clamp(1.0, 10_000.0) as usize);
        let embedder = HashingMultimodalEmbedder::default();
        let mut vectors = embedder
            .embed_text(&[query.as_str()])
            .map_err(map_embed_error)?;
        let vector = vectors.pop();
        let parsed = media_type
            .as_deref()
            .and_then(kivara_core::MediaType::parse);
        let filter = kivara_core::MediaFilter {
            media_type: parsed,
            public_only: true,
            ..kivara_core::MediaFilter::default()
        };
        let hits = self
            .storage
            .search_cross_modal(vector.as_deref(), Some(&query), &filter, top_k)
            .map_err(map_error)?;
        Ok(hits
            .iter()
            .map(|hit| MediaHitDto {
                id: hit.id as f64,
                path: hit.document_path.clone(),
                media_type: hit.metadata.media_type.as_str().to_string(),
                mime: hit.metadata.mime.clone(),
                caption: hit.metadata.caption.clone(),
                score: hit.score as f64,
                lane: hit.lane.clone(),
            })
            .collect())
    }

    /// Low-resource language/script statistics (JSON-encoded maps).
    #[napi]
    pub fn language_stats(&self) -> Result<LanguageStatsDto> {
        let stats = self.storage.language_stats(1_000).map_err(map_error)?;
        let phase8 = self.storage.phase8_stats().map_err(map_error)?;
        Ok(LanguageStatsDto {
            chunks: stats.chunks as f64,
            low_resource: stats.low_resource as f64,
            per_language: serde_json::to_string(&stats.per_language)
                .unwrap_or_else(|_| "{}".to_string()),
            per_script: serde_json::to_string(&stats.per_script)
                .unwrap_or_else(|_| "{}".to_string()),
            tuning_packs: phase8.tuning_packs as f64,
        })
    }

    /// Remembers one agent episode.
    #[napi]
    pub fn remember(
        &self,
        episode: String,
        content: String,
        importance: Option<f64>,
        trust: Option<f64>,
        decay: Option<f64>,
    ) -> Result<f64> {
        let importance = importance.unwrap_or(0.7).clamp(0.0, 1.0);
        let trust = trust.unwrap_or(0.5).clamp(0.0, 1.0);
        let decay = decay.unwrap_or(0.01).clamp(0.0, 1.0);
        self.storage
            .remember_episode(&episode, &content, importance, decay, trust)
            .map(|id| id as f64)
            .map_err(map_error)
    }

    /// Recalls agent episodes ranked by their time-decayed value.
    #[napi]
    pub fn recall(&self, query: String, limit: Option<f64>) -> Result<Vec<EpisodeDto>> {
        let limit = limit.map_or(5usize, |value| value.clamp(1.0, 10_000.0) as usize);
        let episodes = self
            .storage
            .recall_episodes(&query, limit)
            .map_err(map_error)?;
        Ok(episodes
            .iter()
            .map(|item| EpisodeDto {
                id: item.entry.id as f64,
                episode: item.entry.episode_id.clone(),
                content: item.entry.content.clone(),
                importance: item.entry.importance,
                relevance: item.relevance,
                score: item.score,
            })
            .collect())
    }

    /// Dry-run adaptive pruning preview (no data is deleted).
    #[napi]
    pub fn prune_preview(&self) -> Result<PrunePreviewDto> {
        let preview = self
            .storage
            .prune_preview(&kivara_core::PrunePolicy::default())
            .map_err(map_error)?;
        Ok(PrunePreviewDto {
            candidates: preview.candidates.len() as f64,
            total: preview.total as f64,
            estimated_reclaimed_bytes: preview.estimated_reclaimed_bytes as f64,
            approval_token: preview.approval_token,
            requires_approval: preview.requires_approval,
        })
    }

    /// Persists the HNSW graph into the `.kiv` file.
    #[napi(ts_return_type = "Promise<number>")]
    pub fn save_index(&self) -> Result<AsyncTask<SaveIndexTask>> {
        Ok(AsyncTask::new(SaveIndexTask {
            storage: Arc::clone(&self.storage),
            model: self.embedder.model_name().to_string(),
        }))
    }
}

/// Scan untrusted text for prompt injection and invisible control characters.
#[napi]
pub fn security_scan(text: String) -> String {
    let result = kivara_core::sanitize(&text);
    serde_json::json!({
        "suspicious": result.is_suspicious(),
        "control_chars_removed": result.control_chars_removed,
        "findings": result.findings,
        "text": result.text,
    })
    .to_string()
}

/// Provider names shared with the CLI provider matrix.
#[napi]
pub fn provider_matrix() -> Vec<String> {
    [
        "onnx", "hashing", "gemini", "openai", "voyage", "cohere", "jina", "ollama",
    ]
    .iter()
    .map(|name| (*name).to_string())
    .collect()
}
