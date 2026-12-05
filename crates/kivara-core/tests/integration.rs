//! End-to-end integration tests: chunk → store → embed → hybrid retrieve,
//! including on-disk persistence with the real (file-backed) `.kiv` format.

use kivara_core::chunker::{AutoChunker, Chunker, ChunkerConfig};
use kivara_core::search::{SearchFilter, SearchSource};
use kivara_core::storage::Storage;
use kivara_embed::{EmbeddingProvider, HashingEmbedder};

fn expect_ok<T, E: std::fmt::Debug>(result: std::result::Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(err) => panic!("expected success, got: {err:?}"),
    }
}

const OPS_DOC: &str = r#"# Operations Guide

## Retries
Failed calls to the payment API must be retried with exponential backoff.
The retry budget is five attempts per request.

## Logging
Every service writes structured JSON logs to stdout.
"#;

const COOKING_DOC: &str = r#"# Sourdough Basics
Sourdough starter needs daily feeding with flour and water.
Bulk fermentation takes four hours at room temperature.
"#;

fn embed_all(storage: &Storage, embedder: &HashingEmbedder) {
    loop {
        let missing = expect_ok(storage.missing_embedding_chunk_ids(embedder.model_name(), 16));
        if missing.is_empty() {
            return;
        }
        let contents: Vec<&str> = missing
            .iter()
            .map(|(_, content)| content.as_str())
            .collect();
        let vectors = expect_ok(embedder.embed(&contents));
        assert_eq!(vectors.len(), missing.len());
        for ((chunk_id, _), vector) in missing.iter().zip(vectors) {
            expect_ok(storage.set_embedding(*chunk_id, embedder.model_name(), &vector));
        }
    }
}

#[test]
fn end_to_end_chunk_embed_store_and_hybrid_retrieve() {
    let storage = expect_ok(Storage::open_in_memory());
    let embedder = expect_ok(HashingEmbedder::new(HashingEmbedder::DEFAULT_DIM));
    let chunker = AutoChunker::new(ChunkerConfig::default());

    for (path, text) in [("ops.md", OPS_DOC), ("cooking.md", COOKING_DOC)] {
        let chunks = expect_ok(chunker.chunk(text));
        assert!(!chunks.is_empty());
        let kind = AutoChunker::detect_kind(text);
        assert_eq!(kind, kivara_core::DocKind::Markdown);
        let outcome = expect_ok(storage.add_document(path, kind, text, &chunks));
        assert!(!outcome.deduplicated);
    }
    embed_all(&storage, &embedder);

    let stats = expect_ok(storage.stats());
    assert_eq!(stats.documents, 2);
    assert!(stats.embeddings > 0);
    assert_eq!(stats.embeddings, stats.chunks);

    // Hybrid: the retries section should surface for a retry question.
    let query = "how should failed payment calls be retried";
    let mut query_vectors = expect_ok(embedder.embed(&[query]));
    let query_vector = match query_vectors.pop() {
        Some(vector) => vector,
        None => panic!("embedder returned no query vector"),
    };
    let hits = expect_ok(storage.search_hybrid(query, Some(&query_vector), 5, None));
    assert!(!hits.is_empty());
    assert_eq!(hits[0].source, SearchSource::Hybrid);
    assert!(
        hits.iter()
            .take(2)
            .any(|hit| hit.document_path == "ops.md" && hit.hierarchy_path.contains("Retries")),
        "expected the Retries section in the top hits, got: {:?}",
        hits.iter()
            .map(|hit| (&hit.document_path, &hit.hierarchy_path))
            .collect::<Vec<_>>()
    );

    // Lexical-only fallback path (no vector supplied).
    let lexical = expect_ok(storage.search_hybrid("sourdough starter feeding", None, 5, None));
    assert!(!lexical.is_empty());
    assert!(lexical.iter().all(|hit| hit.document_path == "cooking.md"));

    // Vector-only ranking with a model filter.
    let filter = SearchFilter {
        document_path: None,
        collection: None,
        metadata: None,
        embedding_model: Some(embedder.model_name().to_string()),
        metric: None,
    };
    let vector_hits = expect_ok(storage.search_vector(&query_vector, 3, Some(&filter)));
    assert!(!vector_hits.is_empty());
    assert!(
        vector_hits
            .iter()
            .all(|hit| hit.source == SearchSource::Vector)
    );

    // Document-scoped search never leaks other documents.
    let scoped_filter = SearchFilter {
        document_path: Some("cooking.md".into()),
        collection: None,
        metadata: None,
        embedding_model: None,
        metric: None,
    };
    let scoped = expect_ok(storage.search_hybrid(
        "retries backoff",
        Some(&query_vector),
        5,
        Some(&scoped_filter),
    ));
    assert!(scoped.iter().all(|hit| hit.document_path == "cooking.md"));
}

#[test]
fn file_backed_store_persists_documents_fts_and_embeddings() {
    let dir = expect_ok(tempfile::tempdir());
    let db_path = dir.path().join("integration.kiv");
    let embedder = expect_ok(HashingEmbedder::new(HashingEmbedder::DEFAULT_DIM));
    {
        let storage = expect_ok(Storage::open(&db_path));
        let chunks = expect_ok(AutoChunker::default().chunk(OPS_DOC));
        expect_ok(storage.add_document(
            "ops.md",
            AutoChunker::detect_kind(OPS_DOC),
            OPS_DOC,
            &chunks,
        ));
        embed_all(&storage, &embedder);
    }
    // Fresh handle: everything must survive (WAL + main file).
    let storage = expect_ok(Storage::open(&db_path));
    let stats = expect_ok(storage.stats());
    assert_eq!(stats.documents, 1);
    assert_eq!(stats.embeddings, stats.chunks);
    expect_ok(storage.check_fts_integrity());

    let hits = expect_ok(storage.search_lexical("exponential backoff", 5, None));
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].document_path, "ops.md");

    let query_vectors = expect_ok(embedder.embed(&["retry failed calls"]));
    let query_vector = match query_vectors.first() {
        Some(vector) => vector,
        None => panic!("embedder returned no query vector"),
    };
    let vector_hits = expect_ok(storage.search_vector(query_vector, 3, None));
    assert!(!vector_hits.is_empty());
}

#[test]
fn duplicate_ingestion_across_paths_deduplicates() {
    let storage = expect_ok(Storage::open_in_memory());
    let chunks = expect_ok(AutoChunker::default().chunk(COOKING_DOC));
    let first = expect_ok(storage.add_document(
        "a.md",
        AutoChunker::detect_kind(COOKING_DOC),
        COOKING_DOC,
        &chunks,
    ));
    let second = expect_ok(storage.add_document(
        "b.md",
        AutoChunker::detect_kind(COOKING_DOC),
        COOKING_DOC,
        &chunks,
    ));
    assert!(!first.deduplicated);
    assert!(second.deduplicated);
    assert_eq!(expect_ok(storage.stats()).documents, 1);
}
