//! Phase 12 stress hardening — WAL concurrency, citation/HNSW sync under
//! incremental edits and deletes, and malformed-file resilience.
//!
//! Every assertion here is behavioural: no `SQLITE_BUSY`, no deadlock, no
//! stale citation/vector pair, no panic and no partially committed document.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use kivara_core::pipeline::{BatchEmbedder, embed_missing, ingest_inputs};
use kivara_core::search::SearchFilter;
use kivara_core::storage::Storage;
use kivara_core::{Chunk, DocKind, FileStatus, Result, format_citation, load_file};
use rusqlite::Connection;

const MODEL: &str = "stress-hardening-v1";
const DIM: usize = 64;

fn expect_ok<T, E: std::fmt::Debug>(result: std::result::Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("expected success, got: {error:?}"),
    }
}

/// FNV-1a hashing embedder: deterministic, offline, same dimension as VOCAB.
fn embed(text: &str) -> Vec<f32> {
    let mut vector = vec![0.0f32; DIM];
    for token in text
        .split(|ch: char| !ch.is_alphanumeric())
        .filter(|token| token.chars().count() >= 2)
    {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for byte in token.to_lowercase().bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let bucket = (hash as usize) % DIM;
        let sign = if hash & (1 << 63) == 0 { 1.0 } else { -1.0 };
        vector[bucket] += sign;
    }
    let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in &mut vector {
            *value /= norm;
        }
    }
    vector
}

struct TestEmbedder;

impl BatchEmbedder for TestEmbedder {
    fn model_name(&self) -> &str {
        MODEL
    }

    fn embed_batch(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>> {
        Ok(inputs.iter().map(|text| embed(text)).collect())
    }
}

fn chunk(seq: usize, content: &str) -> Chunk {
    Chunk {
        seq,
        content: content.to_string(),
        hierarchy_path: vec!["Stress".to_string(), "Guide".to_string()],
        heading_level: Some(2),
        char_len: content.chars().count(),
        token_estimate: content.chars().count().div_ceil(4),
        metadata: serde_json::json!({ "kind": "stress", "lang": "en" }),
    }
}

fn add_doc(storage: &Storage, path: &str, text: &str, content: &str) {
    expect_ok(storage.add_document(path, DocKind::Markdown, text, &[chunk(0, content)]));
}

fn vector_filter() -> SearchFilter {
    SearchFilter {
        embedding_model: Some(MODEL.to_string()),
        ..SearchFilter::default()
    }
}

fn assert_integrity(path: &Path) {
    let conn = expect_ok(Connection::open(path));
    let result: String = expect_ok(conn.query_row("PRAGMA integrity_check", [], |row| row.get(0)));
    assert_eq!(result, "ok", "SQLite pages must stay consistent");
}

#[test]
fn wal_concurrent_readers_and_writer_survive_ingest_delete_loops() {
    let dir = expect_ok(tempfile::tempdir());
    let bundle = dir.path().join("concurrency.kiv");
    let storage = Arc::new(expect_ok(Storage::open(&bundle)));

    for index in 0..8 {
        let text = format!(
            "# Seed {index}\n\nThe quorum ledger records eight signed reads.\nMarker{index} stays searchable.\n"
        );
        add_doc(
            &storage,
            &format!("seed/{index}.md"),
            &text,
            text.trim_end(),
        );
    }
    expect_ok(embed_missing(&storage, &TestEmbedder, 32));
    expect_ok(storage.persist_vector_index(MODEL));

    let mut readers = Vec::new();
    for _worker in 0..6 {
        let shared = Arc::clone(&storage);
        readers.push(std::thread::spawn(move || {
            let mut failures = Vec::new();
            for round in 0..30 {
                let query = format!("quorum marker{}", round % 8);
                let filter = vector_filter();
                if let Err(error) = shared.search_vector(&embed(&query), 8, Some(&filter)) {
                    failures.push(format!("vector: {error:#}"));
                }
                if let Err(error) = shared.search_lexical(&query, 8, None) {
                    failures.push(format!("lexical: {error:#}"));
                }
                if let Err(error) = shared.stats() {
                    failures.push(format!("stats: {error:#}"));
                }
            }
            failures
        }));
    }

    let writer = {
        let shared = Arc::clone(&storage);
        std::thread::spawn(move || {
            let mut failures = Vec::new();
            for index in 0..16 {
                let path = format!("stress/live-{}.md", index % 4);
                let text =
                    format!("# Live {index}\n\nA signed quorum writes the ledger entry {index}.\n");
                if let Err(error) = shared.add_document(
                    &path,
                    DocKind::Markdown,
                    &text,
                    &[chunk(0, text.trim_end())],
                ) {
                    failures.push(format!("add: {error:#}"));
                }
                if let Err(error) = embed_missing(&shared, &TestEmbedder, 32) {
                    failures.push(format!("embed: {error:#}"));
                }
                let victim = format!("stress/live-{}.md", (index + 2) % 4);
                if let Err(error) = shared.delete_document(&victim) {
                    failures.push(format!("delete: {error:#}"));
                }
            }
            failures
        })
    };

    for reader in readers {
        let failures = expect_ok(reader.join());
        assert!(
            failures.is_empty(),
            "reader saw SQL contention: {failures:#?}"
        );
    }
    let failures = expect_ok(writer.join());
    assert!(
        failures.is_empty(),
        "writer saw SQL contention: {failures:#?}"
    );
    assert!(expect_ok(storage.stats()).documents >= 8);
    assert_integrity(&bundle);
}

#[test]
fn citations_and_hnsw_stay_in_sync_after_delete_and_readd() {
    let dir = expect_ok(tempfile::tempdir());
    let bundle = dir.path().join("citations.kiv");
    let storage = expect_ok(Storage::open(&bundle));
    let path = "guide/page-two.md";

    let original = "# Guide\n\nretry budget line\n\x0c\nprivacy alpha line\naudit note\n";
    add_doc(&storage, path, original, "privacy alpha line");
    expect_ok(embed_missing(&storage, &TestEmbedder, 32));
    expect_ok(storage.persist_vector_index(MODEL));

    let first = expect_ok(storage.search_lexical("privacy", 10, None));
    let first_hit = first
        .iter()
        .find(|hit| hit.document_path == path)
        .expect("privacy chunk must be indexed");
    assert_eq!(first_hit.page_number, Some(2));
    assert!(first_hit.line_start.is_some() && first_hit.line_end.is_some());
    let citation = format_citation(1, first_hit);
    assert!(
        citation.contains("p. 2"),
        "citation lost the page: {citation}"
    );
    let original_line = first_hit.line_start.expect("line provenance");
    let original_chunk = first_hit.chunk_id;

    let vector_hits =
        expect_ok(storage.search_vector(&embed("privacy"), 5, Some(&vector_filter())));
    assert!(vector_hits.iter().any(|hit| hit.chunk_id == original_chunk));

    assert!(
        expect_ok(storage.delete_document(path)),
        "document must be deleted"
    );
    assert!(expect_ok(storage.search_lexical("privacy", 10, None)).is_empty());
    let stale = expect_ok(storage.search_vector(&embed("privacy"), 5, Some(&vector_filter())));
    assert!(
        stale.is_empty(),
        "delete left dangling vector hits: {stale:?}"
    );

    let modified =
        "# Guide\n\nretry budget line\nnew preamble line\n\x0c\nprivacy beta line\naudit note\n";
    add_doc(&storage, path, modified, "privacy beta line");
    expect_ok(embed_missing(&storage, &TestEmbedder, 32));
    let rebuilt = expect_ok(storage.persist_vector_index(MODEL));
    assert!(rebuilt > 0, "HNSW graph must be rebuilt after re-add");

    let after = expect_ok(storage.search_lexical("privacy", 10, None));
    let hit = after
        .iter()
        .find(|hit| hit.document_path == path)
        .expect("re-added chunk must be indexed");
    assert_eq!(hit.page_number, Some(2));
    assert!(hit.content.contains("beta"), "old text survived re-add");
    let new_line = hit.line_start.expect("line provenance");
    assert_ne!(
        new_line, original_line,
        "line citations must follow the edit"
    );
    assert!(format_citation(1, hit).contains("p. 2"));

    let fresh = expect_ok(storage.search_vector(&embed("privacy"), 5, Some(&vector_filter())));
    let fresh_hit = fresh
        .iter()
        .find(|hit| hit.document_path == path)
        .expect("vector lane must see the re-added chunk");
    assert!(fresh_hit.content.contains("beta"), "HNSW served stale text");
    assert_eq!(fresh_hit.chunk_id, hit.chunk_id, "HNSW and FTS disagree");
    assert_integrity(&bundle);
}

#[test]
fn malformed_pdf_docx_html_and_utf8_fail_cleanly_without_partial_commits() {
    let dir = expect_ok(tempfile::tempdir());
    let bundle = dir.path().join("malformed.kiv");
    let storage = expect_ok(Storage::open(&bundle));
    let before = expect_ok(storage.stats());

    let cases: [(PathBuf, Vec<u8>); 4] = [
        (
            dir.path().join("broken.pdf"),
            b"%PDF-1.4\n1 0 obj\ntruncated\xff\xfe".to_vec(),
        ),
        (
            dir.path().join("broken.docx"),
            b"PK\x03\x04not-a-real-zip-archive".to_vec(),
        ),
        (
            dir.path().join("broken.html"),
            b"\xff\xfe<html><body>unclosed".to_vec(),
        ),
        (
            dir.path().join("broken.md"),
            b"# heading\n\xff\xfe invalid utf8".to_vec(),
        ),
    ];

    for (path, bytes) in &cases {
        expect_ok(std::fs::write(path, bytes));
        assert!(
            load_file(path).is_err(),
            "{} should fail cleanly",
            path.display()
        );
    }

    let inputs: Vec<PathBuf> = cases.iter().map(|(path, _)| path.clone()).collect();
    let summary = expect_ok(ingest_inputs(
        &storage,
        &TestEmbedder,
        &inputs,
        false,
        |_outcome| {},
        None,
    ));
    assert_eq!(summary.indexed, 0, "no malformed file may be indexed");
    assert_eq!(summary.failed, 4, "all four failures must be reported");
    assert!(
        summary
            .files
            .iter()
            .all(|outcome| matches!(outcome.status, FileStatus::Failed { .. })),
        "every outcome must be a typed failure"
    );

    let after = expect_ok(storage.stats());
    assert_eq!(after.documents, before.documents);
    assert_eq!(after.chunks, before.chunks);
    assert_eq!(after.embeddings, before.embeddings);
    assert_integrity(&bundle);
}
