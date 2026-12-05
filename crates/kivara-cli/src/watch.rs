//! `kivara watch`: monitor a directory and incrementally index changes.
//!
//! Events from `notify` are collected into debounced batches; creations and
//! modifications are re-ingested (BLAKE3 deduplication makes unchanged files
//! nearly free), removals delete the corresponding document.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::RecvTimeoutError;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use kivara_core::pipeline;
use kivara_core::storage::Storage;

/// Runs the watch loop until the process is interrupted (Ctrl+C).
pub(crate) fn run(dir: PathBuf, db: PathBuf, debounce_ms: u64) -> Result<()> {
    if !dir.is_dir() {
        bail!("{} is not a directory", dir.display());
    }
    let storage = Storage::open(&db).with_context(|| format!("open {}", db.display()))?;
    let (embedder, backend) = crate::select_embedder(None)?;
    let adapter = crate::PipelineEmbedder(Arc::clone(&embedder));
    println!(
        "[watch] {} -> {} (embedder: {backend})",
        dir.display(),
        db.display()
    );

    match pipeline::ingest_inputs(
        &storage,
        &adapter,
        std::slice::from_ref(&dir),
        true,
        crate::print_file_outcome,
        None,
    ) {
        Ok(summary) => {
            println!(
                "[watch] initial sync: {} indexed, {} deduplicated, {} failed",
                summary.indexed, summary.deduplicated, summary.failed
            );
            if summary.vectors_persisted > 0 {
                println!(
                    "[watch] vector index: {} nodes persisted",
                    summary.vectors_persisted
                );
            }
        }
        Err(error) => eprintln!(
            "[watch] initial sync incomplete ({error:#}); embeddings retry on the next change"
        ),
    }

    let (tx, rx) = std::sync::mpsc::channel::<(bool, PathBuf)>();
    let mut watcher = notify::recommended_watcher(
        move |result: std::result::Result<notify::Event, notify::Error>| match result {
            Ok(event) => {
                let removed = matches!(event.kind, notify::EventKind::Remove(_));
                for path in event.paths {
                    let _ = tx.send((removed, path));
                }
            }
            Err(error) => eprintln!("[watch] fs event error: {error}"),
        },
    )?;
    use notify::Watcher;
    watcher.watch(&dir, notify::RecursiveMode::Recursive)?;
    println!("[watch] listening for changes (Ctrl+C to stop)");

    let debounce = Duration::from_millis(debounce_ms.max(200));
    let mut ingest: Vec<PathBuf> = Vec::new();
    let mut queued: HashSet<PathBuf> = HashSet::new();
    let mut delete: Vec<PathBuf> = Vec::new();
    loop {
        match rx.recv_timeout(debounce) {
            Ok((removed, path)) => {
                if !is_supported(&path) {
                    continue;
                }
                if removed {
                    delete.push(path);
                } else if path.is_file() && queued.insert(path.clone()) {
                    ingest.push(path);
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                flush(&storage, &adapter, &mut ingest, &mut queued, &mut delete)?;
            }
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
        }
    }
}

fn flush(
    storage: &Storage,
    adapter: &crate::PipelineEmbedder,
    ingest: &mut Vec<PathBuf>,
    queued: &mut HashSet<PathBuf>,
    delete: &mut Vec<PathBuf>,
) -> Result<()> {
    if ingest.is_empty() && delete.is_empty() {
        return Ok(());
    }
    // Removals first, so editor save cycles (remove + recreate) end with the
    // fresh content indexed.
    let deletes = std::mem::take(delete);
    let mut removed = 0usize;
    for path in &deletes {
        if storage.delete_document(&path.display().to_string())? {
            removed += 1;
        }
    }
    let batch = std::mem::take(ingest);
    queued.clear();
    if !batch.is_empty() {
        println!("[watch] indexing {} change(s)…", batch.len());
        match pipeline::ingest_inputs(
            storage,
            adapter,
            &batch,
            true,
            crate::print_file_outcome,
            None,
        ) {
            Ok(summary) => println!(
                "[watch] batch done: {} indexed, {} deduplicated, {} failed",
                summary.indexed, summary.deduplicated, summary.failed
            ),
            // Chunks were already committed file-by-file; only the embedding
            // step failed. Keep watching — the next change retries it.
            Err(error) => eprintln!(
                "[watch] batch partially failed ({error:#}); embeddings retry on the next change"
            ),
        }
    }
    if removed > 0 {
        println!("[watch] removed {removed} document(s)");
    }
    Ok(())
}

fn is_supported(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| kivara_core::loader::supported_extension(&ext.to_ascii_lowercase()))
}
