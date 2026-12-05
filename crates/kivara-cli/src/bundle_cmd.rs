//! Phase 7 CLI subcommands: version-control-friendly bundle operations,
//! self-evaluation, static HTML export, privacy annotations, observability,
//! distance metrics, cost estimation, adaptive fallback and legacy migration.
//!
//! Every command operates on a single `.kiv` bundle (or two, for `diff`) and
//! never emits telemetry. All output is deterministic JSON or plain text.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use kivara_core::bundle::{MigrationOutcome, Observability, diff_bundle_files, migrate_bundle};
use kivara_core::error::KivaraError;
use kivara_core::eval::{CaseResult, EvalReport, evaluate};
use kivara_core::html_export::export_bundle_html;
use kivara_core::paths::resolve_existing;
use kivara_core::pipeline::BatchEmbedder;
use kivara_core::search::{DistanceMetric, SearchFilter};
use kivara_core::snapshot::BundleDiff;
use kivara_core::storage::Storage;
use kivara_embed::EmbeddingProvider;
use serde_json::{Value, json};

/// A [`BatchEmbedder`] that serves repeated texts from the bundle's
/// content-addressed embedding cache before calling the real provider.
///
/// Unchanged chunks (re-chunking, re-indexing after a partial edit) therefore
/// cost zero API calls; newly computed vectors are written back to the cache
/// so the next run is free too.
pub struct CachedEmbedder<'a> {
    provider: &'a dyn EmbeddingProvider,
    storage: &'a Storage,
}

impl<'a> CachedEmbedder<'a> {
    /// Creates a cache-aware embedder over `provider` and `storage`.
    #[must_use]
    pub fn new(provider: &'a dyn EmbeddingProvider, storage: &'a Storage) -> Self {
        Self { provider, storage }
    }
}

impl BatchEmbedder for CachedEmbedder<'_> {
    fn model_name(&self) -> &str {
        self.provider.model_name()
    }

    fn embed_batch(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, KivaraError> {
        let model = self.provider.model_name();
        let mut results: Vec<Option<Vec<f32>>> = vec![None; inputs.len()];
        let mut misses: Vec<(usize, &str)> = Vec::new();
        for (index, text) in inputs.iter().enumerate() {
            match self.storage.cached_embedding(text, model) {
                Ok(Some(vector)) => results[index] = Some(vector),
                Ok(None) => misses.push((index, *text)),
                Err(error) => {
                    // A cache read failure must never break ingestion.
                    tracing::debug!(%error, "embedding cache lookup failed");
                    misses.push((index, *text));
                }
            }
        }
        if !misses.is_empty() {
            let batch: Vec<&str> = misses.iter().map(|(_, text)| *text).collect();
            let vectors = self
                .provider
                .embed(&batch)
                .map_err(|error| KivaraError::External(format!("{error}")))?;
            if vectors.len() != misses.len() {
                return Err(KivaraError::External(format!(
                    "embedder returned {} vectors for {} inputs",
                    vectors.len(),
                    misses.len()
                )));
            }
            for ((index, text), vector) in misses.into_iter().zip(vectors) {
                if let Err(error) = self.storage.cache_embedding(text, model, &vector) {
                    tracing::debug!(%error, "embedding cache write failed");
                }
                results[index] = Some(vector);
            }
        }
        results
            .into_iter()
            .enumerate()
            .map(|(index, vector)| {
                vector.ok_or_else(|| {
                    KivaraError::External(format!("missing embedding for input {index}"))
                })
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Legacy migration
// ---------------------------------------------------------------------------

/// Migrates a legacy `.kivra` bundle to `.kiv` (keeps the source as backup).
pub fn migrate(path: &Path) -> Result<()> {
    match migrate_bundle(path).map_err(|error| anyhow::anyhow!("{error:#}"))? {
        MigrationOutcome::AlreadyCurrent { path } => {
            println!("already current: {}", path.display());
        }
        MigrationOutcome::Migrated {
            source,
            target,
            schema_version,
        } => {
            println!("migrated: {} → {}", source.display(), target.display());
            println!("schema version: {schema_version}");
            println!("legacy file retained as a backup");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Snapshots, diff, rollback
// ---------------------------------------------------------------------------

/// Opens a bundle, resolving `.kiv` → existing `.kivra` transparently.
fn open(path: &Path) -> Result<Storage> {
    let resolved = resolve_existing(path);
    Storage::open(&resolved).map_err(|error| anyhow::anyhow!("{error:#}"))
}

/// Creates a named snapshot of the current bundle state.
pub fn snapshot(path: &Path, name: &str, note: &str) -> Result<()> {
    let storage = open(path)?;
    let info = storage
        .create_snapshot(name, note)
        .map_err(|error| anyhow::anyhow!("{error:#}"))?;
    println!(
        "snapshot '{}' created: {} documents, {} chunks, {} bytes",
        info.name, info.documents, info.chunks, info.bytes
    );
    Ok(())
}

/// Lists named snapshots.
pub fn snapshots(path: &Path) -> Result<()> {
    let storage = open(path)?;
    let list = storage
        .list_snapshots()
        .map_err(|error| anyhow::anyhow!("{error:#}"))?;
    if list.is_empty() {
        println!("no snapshots yet — use `kivara snapshot <name>`");
        return Ok(());
    }
    for info in list {
        println!(
            "#{} {:<24} {} docs / {} chunks / {} bytes  {}",
            info.id, info.name, info.documents, info.chunks, info.bytes, info.note
        );
    }
    Ok(())
}

fn diff_json(diff: &BundleDiff) -> Value {
    json!({
        "from": diff.from_label,
        "to": diff.to_label,
        "added_documents": diff.added_documents,
        "removed_documents": diff.removed_documents,
        "modified_documents": diff.modified_documents,
        "added_chunks": diff.added_chunks,
        "removed_chunks": diff.removed_chunks,
        "modified_chunks": diff.modified_chunks,
        "metadata_changes": diff.metadata_changes,
        "visibility_changes": diff.visibility_changes,
        "total_changes": diff.total_changes(),
    })
}

/// Diffs two named snapshots in one bundle, or two bundle files.
pub fn diff(
    path: &Path,
    from: &str,
    to: Option<&str>,
    other: Option<&Path>,
    json_output: bool,
) -> Result<()> {
    let diff = if let Some(other) = other {
        diff_bundle_files(&resolve_existing(path), &resolve_existing(other))
            .map_err(|error| anyhow::anyhow!("{error:#}"))?
    } else {
        let storage = open(path)?;
        match to {
            Some(to) => storage
                .diff_snapshots(from, to)
                .map_err(|error| anyhow::anyhow!("{error:#}"))?,
            None => storage
                .diff_current(from)
                .map_err(|error| anyhow::anyhow!("{error:#}"))?,
        }
    };
    if json_output {
        println!("{}", serde_json::to_string_pretty(&diff_json(&diff))?);
    } else {
        print_diff(&diff);
    }
    Ok(())
}

fn print_diff(diff: &BundleDiff) {
    println!("{} → {}", diff.from_label, diff.to_label);
    if diff.is_empty() {
        println!("no changes");
        return;
    }
    for label in &diff.added_documents {
        println!("+ document {label}");
    }
    for label in &diff.removed_documents {
        println!("- document {label}");
    }
    for label in &diff.modified_documents {
        println!("~ document {label}");
    }
    println!(
        "chunks: +{} -{} ~{} (metadata {} / visibility {})",
        diff.added_chunks,
        diff.removed_chunks,
        diff.modified_chunks,
        diff.metadata_changes,
        diff.visibility_changes
    );
    println!("total changes: {}", diff.total_changes());
}

/// Restores a named snapshot.
pub fn rollback(path: &Path, name: &str) -> Result<()> {
    let storage = open(path)?;
    let outcome = storage
        .rollback(name)
        .map_err(|error| anyhow::anyhow!("{error:#}"))?;
    println!(
        "rolled back to '{}': {} documents, {} chunks (format v{})",
        outcome.snapshot, outcome.documents, outcome.chunks, outcome.format
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Distance metrics
// ---------------------------------------------------------------------------

/// Gets or sets the per-collection distance metric.
pub fn metric(path: &Path, collection: &str, set: Option<&str>) -> Result<()> {
    let storage = open(path)?;
    match set {
        Some(name) => {
            let metric = DistanceMetric::parse(name);
            storage
                .set_distance_metric(collection, metric)
                .map_err(|error| anyhow::anyhow!("{error:#}"))?;
            println!("collection '{collection}' metric → {}", metric.as_str());
        }
        None => {
            let metric = storage
                .distance_metric(collection)
                .map_err(|error| anyhow::anyhow!("{error:#}"))?;
            println!("collection '{collection}' metric: {}", metric.as_str());
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Self-evaluating bundles
// ---------------------------------------------------------------------------

/// Adds an evaluation case.
pub fn eval_add(
    path: &Path,
    query: &str,
    expected: &str,
    language: &str,
    note: &str,
) -> Result<()> {
    let storage = open(path)?;
    let case = storage
        .add_eval_case(query, expected, language, note)
        .map_err(|error| anyhow::anyhow!("{error:#}"))?;
    println!(
        "eval case #{}: '{}' → '{}' ({})",
        case.id, case.query, case.expected_id, case.language
    );
    Ok(())
}

/// Lists evaluation cases.
pub fn eval_list(path: &Path) -> Result<()> {
    let storage = open(path)?;
    let cases = storage
        .eval_cases()
        .map_err(|error| anyhow::anyhow!("{error:#}"))?;
    if cases.is_empty() {
        println!("no eval cases — use `kivara eval-add`");
        return Ok(());
    }
    for case in cases {
        println!(
            "#{} [{}] '{}' → '{}' {}",
            case.id, case.language, case.query, case.expected_id, case.note
        );
    }
    Ok(())
}

/// Runs all stored eval cases and prints Hit@K / MRR / latency regressions.
///
/// `embedder` may be `None` to run lexical-only retrieval (useful offline).
pub fn eval(
    path: &Path,
    k: usize,
    baseline: Option<&Path>,
    embedder: Option<(&dyn kivara_embed::EmbeddingProvider, &str)>,
) -> Result<()> {
    if k == 0 {
        bail!("--k must be greater than zero");
    }
    let storage = open(path)?;
    let cases = storage
        .eval_cases()
        .map_err(|error| anyhow::anyhow!("{error:#}"))?;
    if cases.is_empty() {
        println!("no eval cases stored — nothing to evaluate");
        return Ok(());
    }
    let baseline_report: Option<EvalReport> = match baseline {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("read baseline {}", path.display()))?;
            Some(serde_json::from_str(&text).context("parse baseline report")?)
        }
        None => None,
    };

    let mut results: Vec<CaseResult> = Vec::with_capacity(cases.len());
    for case in &cases {
        let started = Instant::now();
        let vector = match embedder {
            Some((provider, _)) => provider
                .embed(&[case.query.as_str()])
                .ok()
                .and_then(|mut vectors| vectors.pop()),
            None => None,
        };
        let filter = SearchFilter {
            embedding_model: embedder.map(|(provider, _)| provider.model_name().to_string()),
            ..SearchFilter::default()
        };
        let hits = storage
            .search_hybrid_with_boost(&case.query, vector.as_deref(), k, Some(&filter), false)
            .map_err(|error| anyhow::anyhow!("{error:#}"))?;
        let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
        // Both document paths and `chunk:<id>` ids are valid expected ids.
        let mut retrieved: Vec<String> = Vec::with_capacity(hits.len() * 2);
        for hit in &hits {
            retrieved.push(hit.document_path.clone());
            retrieved.push(format!("chunk:{}", hit.chunk_id));
        }
        results.push(CaseResult::from_case(case, retrieved, latency_ms));
    }
    let report = evaluate(&results, k, baseline_report.as_ref())
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    if report.regressions.is_empty() {
        println!("no regressions detected");
    } else {
        for regression in &report.regressions {
            println!(
                "REGRESSION {}: {:.4} → {:.4} ({})",
                regression.metric, regression.baseline, regression.current, regression.detail
            );
        }
    }
    Ok(())
}

/// Removes an evaluation case by id.
pub fn eval_remove(path: &Path, id: i64) -> Result<()> {
    let storage = open(path)?;
    let removed = storage
        .delete_eval_case(id)
        .map_err(|error| anyhow::anyhow!("{error:#}"))?;
    println!(
        "eval case #{id} {}",
        if removed { "removed" } else { "not found" }
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Static HTML export
// ---------------------------------------------------------------------------

/// Exports a self-contained, public-only HTML search preview.
pub fn export_html(path: &Path, output: &Path) -> Result<()> {
    if output == path {
        bail!("output path must differ from the bundle path");
    }
    let storage = open(path)?;
    let summary = export_bundle_html(&storage, output, "Kivara")
        .map_err(|error| anyhow::anyhow!("{error:#}"))?;
    println!(
        "exported {} → {}: {} public chunks, {} redacted, {} token centroids, vector lane {}",
        path.display(),
        output.display(),
        summary.exported,
        summary.redacted,
        summary.centroid_tokens,
        if summary.has_vectors { "on" } else { "off" }
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Annotations & observability
// ---------------------------------------------------------------------------

/// Records a good/bad relevance annotation.
pub fn annotate(
    path: &Path,
    query: &str,
    verdict: &str,
    document: &str,
    chunk_id: Option<i64>,
    note: &str,
) -> Result<()> {
    let storage = open(path)?;
    let annotation = storage
        .add_annotation(query, chunk_id, document, verdict, note)
        .map_err(|error| anyhow::anyhow!("{error:#}"))?;
    println!(
        "annotation #{}: {} on '{}' ({})",
        annotation.id, annotation.verdict, annotation.query, annotation.document_path
    );
    Ok(())
}

/// Lists annotations.
pub fn annotations(path: &Path, query: Option<&str>) -> Result<()> {
    let storage = open(path)?;
    let list = storage
        .annotations(query)
        .map_err(|error| anyhow::anyhow!("{error:#}"))?;
    if list.is_empty() {
        println!("no annotations");
        return Ok(());
    }
    for item in list {
        println!(
            "#{} [{}{}] '{}' → {} {}",
            item.id,
            item.verdict,
            item.chunk_id
                .map(|id| format!(" chunk:{id}"))
                .unwrap_or_default(),
            item.query,
            item.document_path,
            item.note
        );
    }
    Ok(())
}

/// Prints the local retrieval observability snapshot.
pub fn observability(path: &Path) -> Result<()> {
    let storage = open(path)?;
    let report: Observability = storage
        .observability()
        .map_err(|error| anyhow::anyhow!("{error:#}"))?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

// ---------------------------------------------------------------------------
// Cost estimation & embedding cache
// ---------------------------------------------------------------------------

/// Estimates the token count and API cost of embedding a set of text files.
pub fn cost(
    inputs: &[PathBuf],
    recursive: bool,
    model: &str,
    price: f64,
    batch_size: usize,
) -> Result<()> {
    use kivara_core::loader::load_file;
    use kivara_core::pipeline::expand_inputs;

    let (files, failures) = expand_inputs(inputs, recursive);
    let mut texts: Vec<String> = Vec::new();
    for file in &files {
        match load_file(file) {
            Ok(loaded) => texts.push(loaded.text),
            Err(error) => eprintln!("(skip {} : {error:#})", file.display()),
        }
    }
    if texts.is_empty() {
        if !failures.is_empty() {
            bail!("no readable input files");
        }
        println!("no text to embed — estimated cost: $0.00");
        return Ok(());
    }
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let estimate = kivara_embed::estimate_ingest_cost(&refs, model, price, batch_size);
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "model": estimate.model,
            "files": files.len(),
            "documents": estimate.chunks,
            "total_chars": estimate.total_chars,
            "estimated_tokens": estimate.estimated_tokens,
            "requests": estimate.requests,
            "usd_per_million_tokens": estimate.price_per_million_tokens,
            "estimated_cost_usd": estimate.estimated_cost_usd,
        }))?
    );
    Ok(())
}

/// Reports the embedding cache size (content-addressed, stored in `.kiv`).
pub fn cache_stats(path: &Path) -> Result<()> {
    let storage = open(path)?;
    let count = storage
        .cached_embedding_count()
        .map_err(|error| anyhow::anyhow!("{error:#}"))?;
    println!("cached embeddings: {count}");
    Ok(())
}

/// Prints the brand/extension compatibility information.
pub fn brand() {
    println!(
        "{} · primary .{} · legacy .{} (opened transparently)",
        kivara_core::paths::BRAND,
        kivara_core::paths::PRIMARY_EXTENSION,
        kivara_core::paths::LEGACY_EXTENSION
    );
    println!("default bundle: {}", kivara_core::paths::DEFAULT_BUNDLE);
}
