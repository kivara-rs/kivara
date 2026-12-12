//! Bundle compatibility and evaluation integration tests.
//!
//! Covers `.kiv` / legacy `.kivra` compatibility, additive schema v5
//! migration, distance metrics, automatic chunk healing, named snapshots /
//! diff / rollback, content-addressed embedding cache, self-evaluating
//! bundles, annotations + observability, static HTML export with private
//! chunk redaction, natural-language filters and the in-memory engine.

use std::fs;

use kivara_core::MemoryBundle;
use kivara_core::chunker::{Chunk, DocKind};
use kivara_core::eval::CaseResult;
use kivara_core::html_export::{HtmlChunk, render_html};
use kivara_core::paths::{LEGACY_EXTENSION, PRIMARY_EXTENSION, resolve_existing};
use kivara_core::privacy::{PRIVATE_MARKER, Visibility, set_metadata_visibility};
use kivara_core::search::{DistanceMetric, SearchFilter, SearchSource};
use kivara_core::storage::{SCHEMA_VERSION, Storage};
use kivara_core::{AutoChunker, Chunker, ChunkerConfig};
use kivara_core::{chunk_fingerprint, plan_healing};
use kivara_core::{diff_bundle_files, embedding_cache_key, migrate_bundle};
use serde_json::json;

fn expect_ok<T, E: std::fmt::Debug>(result: std::result::Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(err) => panic!("expected success, got: {err:?}"),
    }
}

fn chunk(seq: usize, content: &str) -> Chunk {
    Chunk {
        seq,
        content: content.to_string(),
        hierarchy_path: vec!["Guide".into()],
        heading_level: None,
        char_len: content.chars().count(),
        token_estimate: content.chars().count() / 4,
        metadata: json!({ "kind": "text" }),
    }
}

fn private_chunk(seq: usize, content: &str) -> Chunk {
    let mut c = chunk(seq, content);
    set_metadata_visibility(&mut c.metadata, Visibility::Private);
    c
}

fn temp(name: &str) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = expect_ok(tempfile::tempdir());
    let path = dir.path().join(name);
    (dir, path)
}

// ---------------------------------------------------------------------------
// Brand & legacy compatibility
// ---------------------------------------------------------------------------

#[test]
fn legacy_kivra_file_opens_transparently_and_migrates_to_v5() {
    let (_dir, legacy) = temp("legacy.kivra");
    {
        let storage = expect_ok(Storage::open(&legacy));
        expect_ok(storage.add_document(
            "legacy.md",
            DocKind::Text,
            "legacy",
            &[chunk(0, "legacy content about retries")],
        ));
        assert_eq!(expect_ok(storage.stats()).documents, 1);
    }
    // A `.kiv` request resolves to the existing `.kivra` sibling.
    let primary = legacy.with_extension(PRIMARY_EXTENSION);
    assert_eq!(resolve_existing(&primary), legacy);
    assert_eq!(
        legacy.extension().and_then(|e| e.to_str()),
        Some(LEGACY_EXTENSION)
    );

    // Explicit migration copies to `.kiv` and keeps the legacy backup.
    let outcome = expect_ok(migrate_bundle(&legacy));
    match outcome {
        kivara_core::MigrationOutcome::Migrated {
            source,
            target,
            schema_version,
        } => {
            assert_eq!(source, legacy);
            assert!(target.exists());
            assert_eq!(schema_version, SCHEMA_VERSION);
            assert_eq!(
                target.extension().and_then(|e| e.to_str()),
                Some(PRIMARY_EXTENSION)
            );
            let migrated = expect_ok(Storage::open(&target));
            assert_eq!(expect_ok(migrated.stats()).documents, 1);
        }
        kivara_core::MigrationOutcome::AlreadyCurrent { .. } => panic!("expected migration"),
    }
    assert!(
        legacy.exists(),
        "legacy source must be retained as a backup"
    );
}

#[test]
fn already_current_path_is_not_duplicated() {
    let (_dir, path) = temp("current.kiv");
    expect_ok(Storage::open(&path));
    match expect_ok(migrate_bundle(&path)) {
        kivara_core::MigrationOutcome::AlreadyCurrent { path: reported } => {
            assert_eq!(reported, path)
        }
        kivara_core::MigrationOutcome::Migrated { .. } => panic!("unexpected migration"),
    }
}

// ---------------------------------------------------------------------------
// Schema v5, distance metrics and chunk healing
// ---------------------------------------------------------------------------

#[test]
fn schema_v5_and_per_collection_distance_metrics() {
    let storage = expect_ok(Storage::open_in_memory());
    assert_eq!(expect_ok(storage.stats()).schema_version, SCHEMA_VERSION);
    assert_eq!(
        expect_ok(storage.distance_metric("default")),
        DistanceMetric::Cosine
    );
    expect_ok(storage.set_distance_metric("default", DistanceMetric::DotProduct));
    assert_eq!(
        expect_ok(storage.distance_metric("default")),
        DistanceMetric::DotProduct
    );
    expect_ok(storage.set_distance_metric("default", DistanceMetric::Euclidean));
    assert_eq!(
        expect_ok(storage.distance_metric("default")),
        DistanceMetric::Euclidean
    );
    // Other collections are unaffected.
    assert_eq!(
        expect_ok(storage.distance_metric("other")),
        DistanceMetric::Cosine
    );
}

#[test]
fn distance_metrics_score_vectors_distinctly() {
    let a = [1.0, 0.0];
    let b = [0.5, 0.5];
    assert!(expect_ok(DistanceMetric::Cosine.score(&a, &b)) > 0.0);
    assert!(expect_ok(DistanceMetric::DotProduct.score(&a, &b)) > 0.0);
    assert!(expect_ok(DistanceMetric::Euclidean.score(&a, &b)) < 0.0);
    assert!(DistanceMetric::Cosine.score(&[1.0], &[1.0, 2.0]).is_err());
}

#[test]
fn healing_only_reembeds_changed_chunks_and_boundary_neighbors() {
    let old = [
        chunk(0, "alpha unchanged paragraph one"),
        chunk(1, "beta unchanged paragraph two"),
        chunk(2, "gamma OLD paragraph three"),
        chunk(3, "delta unchanged paragraph four"),
    ];
    let new = [
        chunk(0, "alpha unchanged paragraph one"),
        chunk(1, "beta unchanged paragraph two"),
        chunk(2, "gamma NEW paragraph three"),
        chunk(3, "delta unchanged paragraph four"),
    ];
    let old_fp: Vec<String> = old.iter().map(|c| chunk_fingerprint(&c.content)).collect();
    let new_fp: Vec<String> = new.iter().map(|c| chunk_fingerprint(&c.content)).collect();
    let plan = plan_healing(&old_fp, &new_fp);
    // Exactly one chunk changed (index 2); its two immediate neighbors are
    // invalidated as boundary chunks so overlap windows never keep stale
    // vectors, leaving only index 0 with a reusable embedding.
    assert_eq!(plan.changed, 1);
    assert_eq!(plan.boundary, 2);
    assert_eq!(plan.reused, 1);
    assert_eq!(plan.needs_embedding(), 3);
    assert_eq!(plan.reuse, vec![true, false, false, false]);
    assert_eq!(plan.old_index, vec![Some(0), Some(1), None, Some(3)]);
}

// ---------------------------------------------------------------------------
// Snapshots, diff, rollback
// ---------------------------------------------------------------------------

#[test]
fn snapshot_diff_and_rollback_are_version_control_friendly() {
    let storage = expect_ok(Storage::open_in_memory());
    expect_ok(storage.add_document(
        "one.md",
        DocKind::Text,
        "v1",
        &[chunk(0, "first document content")],
    ));
    expect_ok(storage.create_snapshot("v1", "initial"));
    expect_ok(storage.add_document(
        "two.md",
        DocKind::Text,
        "v2",
        &[chunk(0, "second document content")],
    ));

    let diff = expect_ok(storage.diff_current("v1"));
    assert_eq!(diff.added_documents.len(), 1);
    assert!(diff.added_chunks > 0);
    assert!(!diff.is_empty());

    let list = expect_ok(storage.list_snapshots());
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].name, "v1");
    assert_eq!(list[0].documents, 1);

    let outcome = expect_ok(storage.rollback("v1"));
    assert_eq!(outcome.documents, 1);
    assert_eq!(expect_ok(storage.stats()).documents, 1);
    let after = expect_ok(storage.diff_current("v1"));
    assert!(after.is_empty());
}

#[test]
fn diff_two_bundle_files_reports_changes() {
    let (_dir, a) = temp("a.kiv");
    let (_dir2, b) = temp("b.kiv");
    {
        let storage = expect_ok(Storage::open(&a));
        expect_ok(storage.add_document(
            "shared.md",
            DocKind::Text,
            "same",
            &[chunk(0, "shared content")],
        ));
    }
    {
        let storage = expect_ok(Storage::open(&b));
        expect_ok(storage.add_document(
            "shared.md",
            DocKind::Text,
            "same",
            &[chunk(0, "shared content")],
        ));
        expect_ok(storage.add_document(
            "extra.md",
            DocKind::Text,
            "new",
            &[chunk(0, "extra content")],
        ));
    }
    let diff = expect_ok(diff_bundle_files(&a, &b));
    assert_eq!(diff.added_documents.len(), 1);
    assert!(diff.added_chunks > 0);
}

// ---------------------------------------------------------------------------
// Embedding cache, eval, annotations, observability
// ---------------------------------------------------------------------------

#[test]
fn content_addressed_embedding_cache_roundtrips() {
    let storage = expect_ok(Storage::open_in_memory());
    let key_a = embedding_cache_key("same text", "model-a");
    let key_b = embedding_cache_key("same text", "model-b");
    assert_ne!(key_a, key_b, "model id must be part of the cache key");
    assert_eq!(key_a, embedding_cache_key("same text", "model-a"));
    assert!(expect_ok(storage.cached_embedding("same text", "model-a")).is_none());
    expect_ok(storage.cache_embedding("same text", "model-a", &[1.0, 2.0, 3.0]));
    assert_eq!(
        expect_ok(storage.cached_embedding("same text", "model-a")),
        Some(vec![1.0, 2.0, 3.0])
    );
    assert_eq!(expect_ok(storage.cached_embedding_count()), 1);
    // Overwrite is idempotent.
    expect_ok(storage.cache_embedding("same text", "model-a", &[9.0, 8.0, 7.0]));
    assert_eq!(expect_ok(storage.cached_embedding_count()), 1);
}

#[test]
fn eval_cases_annotations_and_observability_are_local() {
    let storage = expect_ok(Storage::open_in_memory());
    expect_ok(storage.add_eval_case("retry policy", "ops.md", "en", "core case"));
    expect_ok(storage.add_eval_case("重试策略", "ops.md", "zh", "cjk case"));
    let cases = expect_ok(storage.eval_cases());
    assert_eq!(cases.len(), 2);
    assert_eq!(cases[1].language, "zh");

    expect_ok(storage.add_annotation("retry policy", Some(7), "ops.md", "good", ""));
    expect_ok(storage.add_annotation("retry policy", None, "ops.md", "bad", ""));
    assert!(storage.add_annotation("q", None, "", "maybe", "").is_err());
    let annotations = expect_ok(storage.annotations(Some("retry policy")));
    assert_eq!(annotations.len(), 2);

    expect_ok(storage.record_query_event(12.0, 4, 0, "hybrid"));
    expect_ok(storage.record_query_event(20.0, 0, 1, "hybrid"));
    let report = expect_ok(storage.observability());
    assert_eq!(report.queries, 2);
    assert_eq!(report.good_annotations, 1);
    assert_eq!(report.bad_annotations, 1);
    assert_eq!(report.eval_cases, 2);
    assert_eq!(report.hit_rate, 0.5);
    assert_eq!(report.fallback_rate, 0.5);
    assert!(report.avg_latency_ms > 0.0);
    assert!(report.p95_latency_ms >= report.avg_latency_ms);
}

#[test]
fn eval_reports_hit_at_k_and_mrr() {
    let cases = vec![
        CaseResult::from_case(
            &kivara_core::EvalCase {
                id: 1,
                query: "a".into(),
                expected_id: "doc.md".into(),
                language: "en".into(),
                note: String::new(),
            },
            vec!["doc.md".into()],
            1.0,
        ),
        CaseResult::from_case(
            &kivara_core::EvalCase {
                id: 2,
                query: "b".into(),
                expected_id: "x.md".into(),
                language: "en".into(),
                note: String::new(),
            },
            vec!["y.md".into(), "x.md".into()],
            3.0,
        ),
    ];
    let report = expect_ok(kivara_core::evaluate(&cases, 2, None));
    assert_eq!(report.hit_at_k, 1.0);
    assert_eq!(report.mrr, 0.75);
    assert_eq!(report.avg_latency_ms, 2.0);
}

// ---------------------------------------------------------------------------
// Static HTML export with private redaction
// ---------------------------------------------------------------------------

#[test]
fn export_html_excludes_private_chunks_from_a_real_bundle() {
    let (_dir, path) = temp("preview.kiv");
    let storage = expect_ok(Storage::open(&path));
    expect_ok(storage.add_document(
        "mixed.md",
        DocKind::Text,
        "mixed",
        &[
            chunk(0, "PUBLIC-MARKER-1111 public information"),
            private_chunk(1, "PRIVATE-MARKER-2222 secret information"),
        ],
    ));
    let public = expect_ok(storage.public_chunks());
    assert_eq!(
        public.len(),
        1,
        "private chunk must not appear in public_chunks"
    );
    assert!(public[0].content.contains("PUBLIC-MARKER-1111"));

    let html_path = path.with_extension("html");
    let summary = expect_ok(kivara_core::export_bundle_html(
        &storage, &html_path, "Kivara",
    ));
    assert_eq!(summary.exported, 1);
    let html = expect_ok(fs::read_to_string(&html_path));
    assert!(!html.contains("PRIVATE-MARKER-2222"));
    assert!(html.contains("PUBLIC-MARKER-1111"));
    assert!(html.contains("<!DOCTYPE html>"));
    assert!(html.contains("kivara-data"));
    assert!(!html.contains("https://"));
}

#[test]
fn inline_private_marker_is_honored_by_the_loader() {
    // The privacy module strips inline directives and tags following chunks.
    let mut chunks = vec![
        chunk(0, &format!("public part {PRIVATE_MARKER}")),
        chunk(1, "confidential figures 9999"),
    ];
    let private = kivara_core::annotate_markers(&mut chunks);
    assert_eq!(private, 2);
    assert_eq!(
        Visibility::from_metadata(&chunks[1].metadata),
        Visibility::Private
    );
    let html_chunks: Vec<HtmlChunk> = chunks
        .iter()
        .map(|c| HtmlChunk {
            chunk_id: c.seq as i64,
            document_path: "doc.md".into(),
            collection: "default".into(),
            seq: c.seq as i64,
            content: c.content.clone(),
            hierarchy_path: String::new(),
            metadata: c.metadata.clone(),
            model: None,
            vector: None,
        })
        .collect();
    let (html, summary) = expect_ok(render_html(&html_chunks, "Kivara"));
    assert_eq!(summary.exported, 0);
    assert_eq!(summary.redacted, 2);
    assert!(!html.contains("confidential figures 9999"));
}

// ---------------------------------------------------------------------------
// Natural-language filter & in-memory engine
// ---------------------------------------------------------------------------

#[test]
fn natural_language_filter_translates_plain_english() {
    let parsed = expect_ok(kivara_core::parse_natural_filter("finance docs from 2026"));
    assert!(!parsed.rules.is_empty());
    assert!(
        parsed
            .rules
            .iter()
            .any(|rule| rule.contains("finance") || rule.contains("category"))
    );
    assert!(kivara_core::parse_natural_filter("").is_err());
}

#[test]
fn in_memory_bundle_is_platform_neutral_and_private_safe() {
    let mut bundle = MemoryBundle::new();
    let ids = expect_ok(bundle.add_document(
        "doc.md",
        "docs",
        "# Guide\n\nHybrid BM25 and dense vector retrieval.",
    ));
    assert!(!ids.is_empty());
    for id in &ids {
        expect_ok(bundle.set_embedding(*id, &[1.0, 0.0, 0.0]));
    }
    let hits = expect_ok(bundle.search_hybrid("BM25", Some(&[1.0, 0.0, 0.0]), 5, None));
    assert!(!hits.is_empty());
    assert_eq!(hits[0].source, SearchSource::Hybrid);
    let bytes = expect_ok(bundle.to_bytes());
    let restored = expect_ok(MemoryBundle::from_bytes(&bytes));
    assert_eq!(restored.stats().chunks, bundle.stats().chunks);
    assert!(MemoryBundle::from_bytes(b"BAD!").is_err());
}

// ---------------------------------------------------------------------------
// DOCX loader
// ---------------------------------------------------------------------------

#[cfg(feature = "docx")]
#[test]
fn docx_loader_end_to_end_extracts_markdown() {
    use std::io::Write;
    let (_dir, path) = temp("sample.docx");
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Release Notes</w:t></w:r></w:p>
    <w:p><w:r><w:t>Version 2.0 ships &amp; improves search.</w:t></w:r></w:p>
  </w:body>
</w:document>"#;
    {
        let file = expect_ok(fs::File::create(&path));
        let mut writer = zip::ZipWriter::new(file);
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        expect_ok(writer.start_file("word/document.xml", options));
        expect_ok(writer.write_all(xml.as_bytes()));
        expect_ok(writer.finish());
    }
    let loaded = expect_ok(kivara_core::load_file(&path));
    let chunker = AutoChunker::new(ChunkerConfig::default());
    let chunks = expect_ok(chunker.chunk(&loaded.text));
    assert!(!chunks.is_empty());
    assert!(loaded.text.contains("# Release Notes"));
    assert!(loaded.text.contains("& improves search"));
}

// ---------------------------------------------------------------------------
// Metadata filter still restricts every lane (regression guard)
// ---------------------------------------------------------------------------

#[test]
fn metadata_filter_restricts_lexical_lane() {
    let storage = expect_ok(Storage::open_in_memory());
    expect_ok(storage.add_document(
        "a.md",
        DocKind::Text,
        "a",
        &[Chunk {
            seq: 0,
            content: "finance report content".into(),
            hierarchy_path: Vec::new(),
            heading_level: None,
            char_len: 22,
            token_estimate: 5,
            metadata: json!({ "category": "finance" }),
        }],
    ));
    expect_ok(storage.add_document(
        "b.md",
        DocKind::Text,
        "b",
        &[Chunk {
            seq: 0,
            content: "sports report content".into(),
            hierarchy_path: Vec::new(),
            heading_level: None,
            char_len: 21,
            token_estimate: 5,
            metadata: json!({ "category": "sports" }),
        }],
    ));
    let filter = SearchFilter {
        metadata: Some(kivara_core::MetadataFilter::eq(
            "category",
            kivara_core::Scalar::String("finance".into()),
        )),
        ..SearchFilter::default()
    };
    let hits = expect_ok(storage.search_lexical("report", 10, Some(&filter)));
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].document_path, "a.md");
}
