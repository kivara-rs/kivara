//! Shared ingestion pipeline used by the CLI, the Python bindings and
//! `kivara watch`.
//!
//! The pipeline expands file/directory inputs, loads every supported format,
//! chunks (code-aware for source files), ingests transactionally, embeds all
//! missing vectors in batches and persists the HNSW index — all while staying
//! decoupled from any concrete embedding backend through [`BatchEmbedder`].

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::chunker::{AutoChunker, Chunker, ChunkerConfig, CodeChunker};
use crate::error::Result;
use crate::loader::{SourceFormat, collect_files, load_file};
use crate::storage::Storage;

/// Default number of inputs per embedding batch.
pub const DEFAULT_BATCH_SIZE: usize = 32;

/// Minimal embedding surface the pipeline needs; adapters bridge concrete
/// providers (see `kivara-embed`) to this trait.
pub trait BatchEmbedder: Send + Sync {
    /// Identifier persisted next to vectors in the `.kiv` file.
    fn model_name(&self) -> &str;

    /// Embeds a batch of inputs, one vector per input, in order.
    ///
    /// # Errors
    /// Fails when the backend cannot process the batch.
    fn embed_batch(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>>;
}

/// Outcome of ingesting one input file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileOutcome {
    /// File that was processed.
    pub path: PathBuf,
    /// What happened to it.
    pub status: FileStatus,
}

/// Per-file ingestion status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "status")]
pub enum FileStatus {
    /// Freshly indexed with the given chunk count.
    Indexed {
        /// Number of chunks produced.
        chunks: usize,
    },
    /// Identical content was already indexed (BLAKE3 dedup).
    Deduplicated,
    /// Ingestion failed; the store was left untouched.
    Failed {
        /// Why the file could not be ingested.
        reason: String,
    },
}

/// Aggregate result of one [`ingest_inputs`] call.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestSummary {
    /// Files freshly indexed.
    pub indexed: usize,
    /// Files skipped by content deduplication.
    pub deduplicated: usize,
    /// Files that failed.
    pub failed: usize,
    /// HNSW nodes persisted after embedding.
    pub vectors_persisted: usize,
    /// Per-file outcomes, in processing order.
    pub files: Vec<FileOutcome>,
}

/// Expands file and directory inputs into the concrete file list.
///
/// Directories are scanned (recursively when requested); missing paths are
/// reported as failures. The list is sorted and deduplicated for
/// deterministic ingestion.
#[must_use]
pub fn expand_inputs(inputs: &[PathBuf], recursive: bool) -> (Vec<PathBuf>, Vec<FileOutcome>) {
    let mut files: Vec<PathBuf> = Vec::new();
    let mut failures: Vec<FileOutcome> = Vec::new();
    for input in inputs {
        if input.is_dir() {
            match collect_files(input, recursive) {
                Ok(collected) => files.extend(collected),
                Err(error) => failures.push(FileOutcome {
                    path: input.clone(),
                    status: FileStatus::Failed {
                        reason: format!("{error:#}"),
                    },
                }),
            }
        } else if input.is_file() {
            files.push(input.clone());
        } else {
            failures.push(FileOutcome {
                path: input.clone(),
                status: FileStatus::Failed {
                    reason: "no such file or directory".into(),
                },
            });
        }
    }
    files.sort();
    files.dedup();
    (files, failures)
}

/// Ingests the given files/directories end-to-end.
///
/// Per-file failures are reported through `on_file` and counted in the
/// summary without aborting the batch. After all files are stored, chunks
/// still missing vectors for the embedder's model are embedded in batches
/// and the HNSW index is persisted into the `.kiv` file.
///
/// # Errors
/// Fails on embedding or persistence errors (per-file failures do not
/// propagate).
pub fn ingest_inputs(
    storage: &Storage,
    embedder: &dyn BatchEmbedder,
    inputs: &[PathBuf],
    recursive: bool,
    mut on_file: impl FnMut(&FileOutcome),
    collection: Option<&str>,
) -> Result<IngestSummary> {
    let (files, mut failures) = expand_inputs(inputs, recursive);
    let chunker = AutoChunker::new(ChunkerConfig::default());
    let code_chunker = CodeChunker::new();

    let mut summary = IngestSummary::default();
    for outcome in failures.drain(..) {
        on_file(&outcome);
        summary.failed += 1;
        summary.files.push(outcome);
    }

    for file in &files {
        let outcome = ingest_one(storage, embedder, &chunker, &code_chunker, file, collection);
        let outcome = match outcome {
            Ok(outcome) => outcome,
            Err(status) => FileOutcome {
                path: file.clone(),
                status,
            },
        };
        match &outcome.status {
            FileStatus::Indexed { .. } => summary.indexed += 1,
            FileStatus::Deduplicated => summary.deduplicated += 1,
            FileStatus::Failed { .. } => summary.failed += 1,
        }
        on_file(&outcome);
        summary.files.push(outcome);
    }

    embed_missing(storage, embedder, DEFAULT_BATCH_SIZE)?;
    summary.vectors_persisted = storage.persist_vector_index(embedder.model_name())?;
    Ok(summary)
}

fn ingest_one(
    storage: &Storage,
    _embedder: &dyn BatchEmbedder,
    chunker: &AutoChunker,
    code_chunker: &CodeChunker,
    file: &Path,
    collection: Option<&str>,
) -> std::result::Result<FileOutcome, FileStatus> {
    let loaded = load_file(file).map_err(|error| FileStatus::Failed {
        reason: format!("{error:#}"),
    })?;
    let mut chunks = match loaded.format {
        SourceFormat::Code => code_chunker.chunk(&loaded.text),
        _ => chunker.chunk(&loaded.text),
    }
    .map_err(|error| FileStatus::Failed {
        reason: format!("{error:#}"),
    })?;
    // Inline `<!-- kivara:private -->` / `<!-- kivara:public -->` directives
    // are interpreted here so chunk-level sensitivity tags are stored in the
    // bundle and enforced by static HTML export.
    let _private_chunks = crate::privacy::annotate_markers(&mut chunks);
    if chunks.len() > crate::loader::IngestLimits::default().max_chunks_per_document {
        return Err(FileStatus::Failed {
            reason: format!("max_chunks_per_document exceeded ({} chunks)", chunks.len()),
        });
    }
    let document_path = file.display().to_string();
    let outcome = storage
        .add_document_in_collection(
            &document_path,
            collection.unwrap_or("default"),
            loaded.doc_kind,
            &loaded.text,
            &chunks,
        )
        .map_err(|error| FileStatus::Failed {
            reason: format!("{error:#}"),
        })?;
    if outcome.deduplicated {
        Ok(FileOutcome {
            path: file.to_path_buf(),
            status: FileStatus::Deduplicated,
        })
    } else {
        Ok(FileOutcome {
            path: file.to_path_buf(),
            status: FileStatus::Indexed {
                chunks: outcome.document.chunk_count as usize,
            },
        })
    }
}

/// Embeds every chunk still missing a vector for the embedder's model.
///
/// # Errors
/// Fails on embedding or storage errors.
pub fn embed_missing(
    storage: &Storage,
    embedder: &dyn BatchEmbedder,
    batch_size: usize,
) -> Result<()> {
    let batch = batch_size.max(1);
    loop {
        let missing = storage.missing_embedding_chunk_ids(embedder.model_name(), batch)?;
        if missing.is_empty() {
            return Ok(());
        }
        let contents: Vec<&str> = missing
            .iter()
            .map(|(_, content)| content.as_str())
            .collect();
        let vectors = embedder.embed_batch(&contents)?;
        if vectors.len() != missing.len() {
            return Err(crate::error::KivaraError::External(format!(
                "embedder returned {} vectors for {} inputs",
                vectors.len(),
                missing.len()
            )));
        }
        for ((chunk_id, _), vector) in missing.iter().zip(vectors) {
            storage.set_embedding(*chunk_id, embedder.model_name(), &vector)?;
        }
        if missing.len() < batch {
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed_test_support::TestEmbedder;
    use std::fs;

    fn expect_ok<T, E: std::fmt::Debug>(result: std::result::Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(err) => panic!("expected success, got: {err:?}"),
        }
    }

    #[test]
    fn pipeline_ingests_mixed_formats_and_persists_index() {
        let dir = expect_ok(tempfile::tempdir());
        let root = dir.path();
        fs::write(root.join("doc.md"), "# Title\nbody text for retrieval\n").expect("write md");
        fs::write(root.join("code.rs"), "fn alpha() {\n    one();\n}\n").expect("write rs");
        fs::create_dir_all(root.join("nested")).expect("mkdir");
        fs::write(root.join("nested/skip.zip"), [0u8, 1, 2]).expect("write binary");

        let storage = expect_ok(Storage::open_in_memory());
        let embedder = TestEmbedder;
        let mut seen = 0usize;
        let summary = expect_ok(ingest_inputs(
            &storage,
            &embedder,
            &[root.to_path_buf()],
            true,
            |_| seen += 1,
            None,
        ));

        assert_eq!(summary.indexed, 2, "zip is filtered out: {summary:?}");
        assert_eq!(summary.failed, 0);
        assert_eq!(seen, 2);
        assert_eq!(summary.vectors_persisted, summary.files.len());
        let stats = expect_ok(storage.stats());
        assert_eq!(stats.documents, 2);
        assert_eq!(stats.embeddings, stats.chunks);
    }

    #[test]
    fn pipeline_reports_failures_and_continues() {
        let dir = expect_ok(tempfile::tempdir());
        let root = dir.path();
        fs::write(root.join("good.md"), "good content here\n").expect("write");
        fs::write(root.join("bad.md"), [0u8, 159, 146, 150]).expect("write invalid utf-8");

        let storage = expect_ok(Storage::open_in_memory());
        let embedder = TestEmbedder;
        let summary = expect_ok(ingest_inputs(
            &storage,
            &embedder,
            &[root.to_path_buf()],
            false,
            |_| {},
            None,
        ));
        assert_eq!(summary.indexed, 1);
        assert_eq!(summary.failed, 1);
        assert!(
            summary
                .files
                .iter()
                .any(|file| matches!(file.status, FileStatus::Failed { .. }))
        );
        // The good file still made it in, embedded and searchable.
        assert!(!expect_ok(storage.search_lexical("good content", 5, None)).is_empty());
    }

    #[test]
    fn pipeline_deduplicates_unchanged_content() {
        let dir = expect_ok(tempfile::tempdir());
        let root = dir.path();
        fs::write(root.join("same.md"), "identical bytes\n").expect("write");

        let storage = expect_ok(Storage::open_in_memory());
        let embedder = TestEmbedder;
        let first = expect_ok(ingest_inputs(
            &storage,
            &embedder,
            &[root.join("same.md")],
            false,
            |_| {},
            None,
        ));
        let second = expect_ok(ingest_inputs(
            &storage,
            &embedder,
            &[root.join("same.md")],
            false,
            |_| {},
            None,
        ));
        assert_eq!(first.deduplicated, 0);
        assert_eq!(second.deduplicated, 1);
        assert_eq!(second.indexed, 0);
    }

    #[test]
    fn expand_inputs_reports_missing_paths() {
        let (files, failures) = expand_inputs(&[PathBuf::from("definitely/missing.md")], false);
        assert!(files.is_empty());
        assert_eq!(failures.len(), 1);
    }
}
