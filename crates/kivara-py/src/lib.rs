#![forbid(unsafe_code)]
//! # kivara (Python bindings)
//!
//! Pythonic access to the Kivara single-file embedded RAG engine:
//!
//! ```python
//! from kivara import Kivara
//! db = Kivara("knowledge.kiv")                 # hashing embedder by default
//! db.add("./docs", recursive=True)              # md / code / pdf / html
//! results = db.query("How do retries work?", top_k=5)
//! db.close()
//! ```
//!
//! Embedding and search release the Python GIL (`py.detach`), so
//! multithreaded and async applications get full native Rust speed. Set
//! `model="onnx"` to use real local ONNX embeddings; if the ONNX runtime or
//! model is unavailable, construction raises a clear error and
//! `model="hashing"` is the zero-download offline alternative.
//!
//! Build with [maturin](https://www.maturin.rs): `maturin develop --release`.

use std::path::PathBuf;
use std::sync::Arc;

use kivara_core::KivaraError;
use kivara_core::pipeline::{self, BatchEmbedder};
use kivara_core::storage::Storage;
use kivara_embed::{EmbeddingProvider, HashingEmbedder, MultimodalEmbedder};
use pyo3::Py;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyList};

/// Bridges `kivara-embed` providers to the core pipeline's [`BatchEmbedder`].
struct EmbedderAdapter(Arc<dyn EmbeddingProvider>);

impl BatchEmbedder for EmbedderAdapter {
    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    fn embed_batch(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, KivaraError> {
        self.0
            .embed(inputs)
            .map_err(|error| KivaraError::External(format!("{error}")))
    }
}

fn to_py_error(error: KivaraError) -> PyErr {
    PyValueError::new_err(format!("{error:#}"))
}

/// Open (or create) a single-file Kivara index.
///
/// Args:
///     path: Path to the `.kiv` file (created when missing).
///     model: `"hashing"` (default, offline & deterministic) or `"onnx"`
///         (real local embeddings via fastembed; requires the ONNX runtime
///         and downloads the model on first use unless `KIVARA_MODEL_DIR`
///         points at local model files).
#[pyclass]
struct Kivara {
    storage: Arc<Storage>,
    embedder: Arc<dyn EmbeddingProvider>,
}

#[pymethods]
impl Kivara {
    #[new]
    #[pyo3(signature = (path, model = "hashing"))]
    fn new(py: Python<'_>, path: String, model: &str) -> PyResult<Self> {
        let storage = Arc::new(py.detach(|| Storage::open(&path)).map_err(to_py_error)?);
        let embedder: Arc<dyn EmbeddingProvider> = match model {
            "onnx" => match kivara_embed::FastEmbedProvider::new(
                kivara_embed::FastEmbedProvider::DEFAULT_MODEL,
            ) {
                Ok(provider) => Arc::new(provider),
                Err(error) => {
                    return Err(PyValueError::new_err(format!(
                        "onnx embedder unavailable: {error}; use model=\"hashing\" for the offline fallback"
                    )));
                }
            },
            _ => Arc::new(
                HashingEmbedder::new(HashingEmbedder::DEFAULT_DIM)
                    .map_err(|error| PyValueError::new_err(format!("{error}")))?,
            ),
        };
        Ok(Self { storage, embedder })
    }

    /// Ingest files and directories.
    ///
    /// Args:
    ///     path: A file or a directory (see ``recursive``).
    ///     recursive: Recurse into subdirectories (default ``False``).
    ///
    /// Returns:
    ///     dict with ``indexed``, ``deduplicated``, ``failed``,
    ///     ``vectors_persisted`` and per-file outcomes.
    #[pyo3(signature = (path, recursive = false, collection = None))]
    fn add(
        &self,
        py: Python<'_>,
        path: String,
        recursive: bool,
        collection: Option<&str>,
    ) -> PyResult<Py<PyDict>> {
        let storage = Arc::clone(&self.storage);
        let embedder = Arc::clone(&self.embedder);
        let collection = collection.map(str::to_string);
        let summary = py
            .detach(move || {
                pipeline::ingest_inputs(
                    &storage,
                    &EmbedderAdapter(embedder),
                    &[PathBuf::from(path)],
                    recursive,
                    |_| {},
                    collection.as_deref(),
                )
            })
            .map_err(to_py_error)?;

        let result = PyDict::new(py);
        result.set_item("indexed", summary.indexed)?;
        result.set_item("deduplicated", summary.deduplicated)?;
        result.set_item("failed", summary.failed)?;
        result.set_item("vectors_persisted", summary.vectors_persisted)?;
        let files = summary
            .files
            .iter()
            .map(|file| {
                let entry = PyDict::new(py);
                entry.set_item("path", file.path.display().to_string())?;
                entry.set_item("status", serde_outcome_tag(&file.status))?;
                entry.set_item(
                    "chunks",
                    match &file.status {
                        pipeline::FileStatus::Indexed { chunks } => Some(*chunks),
                        _ => None,
                    },
                )?;
                entry.set_item(
                    "reason",
                    match &file.status {
                        pipeline::FileStatus::Failed { reason } => Some(reason.clone()),
                        _ => None,
                    },
                )?;
                Ok(entry)
            })
            .collect::<PyResult<Vec<_>>>()?;
        result.set_item("files", PyList::new(py, &files)?.unbind())?;
        Ok(result.unbind())
    }

    /// Run a hybrid (BM25 + HNSW vector, RRF-fused, graph-boosted) query.
    ///
    /// Args:
    ///     query: Natural-language query.
    ///     top_k: Maximum number of results (default 8).
    ///
    /// Returns:
    ///     list of dicts: ``score``, ``source``, ``document``, ``hierarchy``,
    ///     ``seq``, ``chunk_id`` and ``content``.
    #[pyo3(signature = (query, top_k = 8, collection = None))]
    fn query(
        &self,
        py: Python<'_>,
        query: String,
        top_k: usize,
        collection: Option<&str>,
    ) -> PyResult<Py<PyList>> {
        let storage = Arc::clone(&self.storage);
        let embedder = Arc::clone(&self.embedder);
        let collection = collection.map(str::to_string);
        let hits = py
            .detach(
                move || -> Result<Vec<kivara_core::SearchHit>, KivaraError> {
                    let mut vector = None;
                    let mut vectors = embedder
                        .embed(&[query.as_str()])
                        .map_err(|error| KivaraError::External(format!("{error}")))?;
                    if let Some(embedded) = vectors.pop() {
                        vector = Some(embedded);
                    }
                    let filter = kivara_core::SearchFilter {
                        document_path: None,
                        collection,
                        metadata: None,
                        embedding_model: Some(embedder.model_name().to_string()),
                        metric: None,
                    };
                    storage.search_hybrid_with_boost(
                        &query,
                        vector.as_deref(),
                        top_k,
                        Some(&filter),
                        true,
                    )
                },
            )
            .map_err(to_py_error)?;

        let items: Vec<Bound<'_, PyDict>> = hits
            .iter()
            .map(|hit| {
                let entry = PyDict::new(py);
                entry.set_item("score", hit.score)?;
                entry.set_item("source", hit.source.as_str())?;
                entry.set_item("document", hit.document_path.clone())?;
                entry.set_item("hierarchy", hit.hierarchy_path.clone())?;
                entry.set_item("seq", hit.seq)?;
                entry.set_item("chunk_id", hit.chunk_id)?;
                entry.set_item("content", hit.content.clone())?;
                Ok(entry)
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyList::new(py, &items)?.unbind())
    }

    /// Aggregate index statistics as a dict (optionally scoped to a collection).
    #[pyo3(signature = (collection = None))]
    fn stats(&self, py: Python<'_>, collection: Option<&str>) -> PyResult<Py<PyDict>> {
        let storage = Arc::clone(&self.storage);
        let collection = collection.map(str::to_string);
        let stats = py
            .detach(move || storage.stats_in_collection(collection.as_deref()))
            .map_err(to_py_error)?;
        let result = PyDict::new(py);
        result.set_item("documents", stats.documents)?;
        result.set_item("chunks", stats.chunks)?;
        result.set_item("embeddings", stats.embeddings)?;
        result.set_item("entities", stats.entities)?;
        result.set_item("total_chars", stats.total_chars)?;
        result.set_item("schema_version", stats.schema_version)?;
        result.set_item("file_bytes", stats.file_bytes)?;
        Ok(result.unbind())
    }

    /// List document paths currently in the index.
    fn documents(&self, py: Python<'_>) -> PyResult<Py<PyList>> {
        let storage = Arc::clone(&self.storage);
        let documents = py
            .detach(move || storage.list_documents())
            .map_err(to_py_error)?;
        let paths: Vec<String> = documents.iter().map(|doc| doc.path.clone()).collect();
        Ok(PyList::new(py, &paths)?.unbind())
    }

    /// Delete a document (and its chunks, graph edges and embeddings).
    fn delete(&self, py: Python<'_>, path: String) -> PyResult<bool> {
        let storage = Arc::clone(&self.storage);
        py.detach(move || storage.delete_document(&path))
            .map_err(to_py_error)
    }

    /// Explicitly persist the HNSW vector index into the file.
    fn save_index(&self, py: Python<'_>) -> PyResult<usize> {
        let storage = Arc::clone(&self.storage);
        let model = self.embedder.model_name().to_string();
        py.detach(move || storage.persist_vector_index(&model))
            .map_err(to_py_error)
    }

    /// Store an image/audio/video asset inside the `.kiv` bundle.
    ///
    /// Args:
    ///     path: Path to the media file (extension determines the media type).
    ///     caption: Caption or transcript used for cross-modal retrieval.
    ///     collection: Logical collection (default ``"default"``).
    ///
    /// Returns the stored asset id.
    #[pyo3(signature = (path, caption = "", collection = "default"))]
    fn media_add(
        &self,
        py: Python<'_>,
        path: String,
        caption: &str,
        collection: &str,
    ) -> PyResult<i64> {
        let storage = Arc::clone(&self.storage);
        let caption = caption.to_string();
        let collection = collection.to_string();
        let bytes = std::fs::read(&path)
            .map_err(|error| PyValueError::new_err(format!("read {path}: {error}")))?;
        py.detach(move || -> PyResult<i64> {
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
            let id = storage.add_media(&input).map_err(to_py_error)?;
            let detail = storage
                .media(id)
                .map_err(to_py_error)?
                .ok_or_else(|| PyValueError::new_err("media asset missing after insert"))?;
            let modality = match detail.record.metadata.media_type {
                kivara_core::MediaType::Image => kivara_embed::Modality::Image,
                kivara_core::MediaType::Audio => kivara_embed::Modality::Audio,
                kivara_core::MediaType::Video => kivara_embed::Modality::Video,
            };
            let embedder = kivara_embed::HashingMultimodalEmbedder::default();
            let vector = embedder
                .embed_media(modality, &bytes, &caption)
                .map_err(|error| PyValueError::new_err(format!("{error}")))?;
            storage
                .set_media_vector(id, embedder.model_name(), &vector)
                .map_err(to_py_error)?;
            Ok(id)
        })
    }

    /// Cross-modal search (text -> image/audio/video).
    #[pyo3(signature = (query, top_k = 5, media_type = None))]
    fn media_search(
        &self,
        py: Python<'_>,
        query: String,
        top_k: usize,
        media_type: Option<String>,
    ) -> PyResult<Py<PyList>> {
        let storage = Arc::clone(&self.storage);
        let hits = py.detach(move || -> PyResult<Vec<kivara_core::MediaHit>> {
            let embedder = kivara_embed::HashingMultimodalEmbedder::default();
            let mut vectors = embedder
                .embed_text(&[query.as_str()])
                .map_err(|error| PyValueError::new_err(format!("{error}")))?;
            let vector = vectors.pop();
            let parsed = media_type
                .as_deref()
                .and_then(kivara_core::MediaType::parse);
            let filter = kivara_core::MediaFilter {
                media_type: parsed,
                public_only: true,
                ..kivara_core::MediaFilter::default()
            };
            storage
                .search_cross_modal(vector.as_deref(), Some(&query), &filter, top_k)
                .map_err(to_py_error)
        })?;
        let items: Vec<Bound<'_, PyDict>> = hits
            .iter()
            .map(|hit| {
                let entry = PyDict::new(py);
                entry.set_item("id", hit.id)?;
                entry.set_item("path", hit.document_path.clone())?;
                entry.set_item("media_type", hit.metadata.media_type.as_str())?;
                entry.set_item("caption", hit.metadata.caption.clone())?;
                entry.set_item("score", hit.score)?;
                entry.set_item("lane", hit.lane.clone())?;
                Ok(entry)
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyList::new(py, &items)?.unbind())
    }

    /// Low-resource language/script statistics plus multilingual retrieval counters.
    fn language_stats(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let storage = Arc::clone(&self.storage);
        let (stats, phase8) = py.detach(move || -> PyResult<_> {
            let stats = storage.language_stats(1_000).map_err(to_py_error)?;
            let phase8 = storage.phase8_stats().map_err(to_py_error)?;
            Ok((stats, phase8))
        })?;
        let result = PyDict::new(py);
        result.set_item("chunks", stats.chunks)?;
        result.set_item("low_resource", stats.low_resource)?;
        let languages = PyDict::new(py);
        for (key, value) in &stats.per_language {
            languages.set_item(key, value)?;
        }
        let scripts = PyDict::new(py);
        for (key, value) in &stats.per_script {
            scripts.set_item(key, value)?;
        }
        result.set_item("per_language", languages)?;
        result.set_item("per_script", scripts)?;
        result.set_item("media_assets", phase8.media.total)?;
        result.set_item("tuning_packs", phase8.tuning_packs)?;
        result.set_item("episodes", phase8.episodes)?;
        Ok(result.unbind())
    }

    /// Remember one agent episode, scored by recency x importance x trust.
    #[pyo3(signature = (episode, content, importance = 0.7, trust = 0.5, decay = 0.01))]
    fn remember(
        &self,
        py: Python<'_>,
        episode: String,
        content: String,
        importance: f64,
        trust: f64,
        decay: f64,
    ) -> PyResult<i64> {
        let storage = Arc::clone(&self.storage);
        py.detach(move || {
            storage
                .remember_episode(&episode, &content, importance, decay, trust)
                .map_err(to_py_error)
        })
    }

    /// Recall agent episodes ranked by their decayed value.
    #[pyo3(signature = (query, limit = 5))]
    fn recall(&self, py: Python<'_>, query: String, limit: usize) -> PyResult<Py<PyList>> {
        let storage = Arc::clone(&self.storage);
        let episodes = py
            .detach(move || storage.recall_episodes(&query, limit))
            .map_err(to_py_error)?;
        let items: Vec<Bound<'_, PyDict>> = episodes
            .iter()
            .map(|item| {
                let entry = PyDict::new(py);
                entry.set_item("id", item.entry.id)?;
                entry.set_item("episode", item.entry.episode_id.clone())?;
                entry.set_item("content", item.entry.content.clone())?;
                entry.set_item("importance", item.entry.importance)?;
                entry.set_item("relevance", item.relevance)?;
                entry.set_item("score", item.score)?;
                Ok(entry)
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyList::new(py, &items)?.unbind())
    }

    /// Dry-run adaptive index pruning preview (no data is deleted).
    fn prune_preview(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let storage = Arc::clone(&self.storage);
        let preview = py
            .detach(move || storage.prune_preview(&kivara_core::PrunePolicy::default()))
            .map_err(to_py_error)?;
        let result = PyDict::new(py);
        result.set_item("total", preview.total)?;
        result.set_item(
            "estimated_reclaimed_bytes",
            preview.estimated_reclaimed_bytes,
        )?;
        result.set_item("approval_token", preview.approval_token)?;
        result.set_item("requires_approval", preview.requires_approval)?;
        result.set_item("candidates", preview.candidates.len())?;
        Ok(result.unbind())
    }

    /// Persist the HNSW vector index and release this handle.
    ///
    /// SQLite connections are closed when the object is dropped, so this is
    /// optional; it simply guarantees the on-disk vector index is current.
    /// Safe to call more than once, and also used by the module doc example.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let storage = Arc::clone(&self.storage);
        let model = self.embedder.model_name().to_string();
        py.detach(move || storage.persist_vector_index(&model))
            .map_err(to_py_error)?;
        Ok(())
    }

    /// Context-manager support: ``with Kivara(path) as db: ...``.
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &self,
        _exc_type: Py<PyAny>,
        _exc_value: Py<PyAny>,
        _traceback: Py<PyAny>,
    ) -> PyResult<()> {
        Ok(())
    }
}

fn serde_outcome_tag(status: &pipeline::FileStatus) -> &'static str {
    match status {
        pipeline::FileStatus::Indexed { .. } => "indexed",
        pipeline::FileStatus::Deduplicated => "deduplicated",
        pipeline::FileStatus::Failed { .. } => "failed",
    }
}

/// Python module entry point.
/// Scan untrusted text for prompt injection and invisible control characters.
#[pyfunction]
#[pyo3(name = "security_scan")]
fn security_scan_py(text: &str) -> String {
    let result = kivara_core::sanitize(text);
    serde_json::json!({
        "suspicious": result.is_suspicious(),
        "control_chars_removed": result.control_chars_removed,
        "findings": result.findings,
        "text": result.text,
    })
    .to_string()
}

/// Provider names shared with the CLI provider matrix.
#[pyfunction]
#[pyo3(name = "provider_matrix")]
fn provider_matrix_py() -> Vec<&'static str> {
    vec![
        "onnx", "hashing", "gemini", "openai", "voyage", "cohere", "jina", "ollama",
    ]
}

#[pymodule]
fn kivara(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Kivara>()?;
    module.add_function(wrap_pyfunction!(security_scan_py, module)?)?;
    module.add_function(wrap_pyfunction!(provider_matrix_py, module)?)?;
    Ok(())
}
