//! Phase 11 Anchor Matrix — full stability & cross-feature audit.
//!
//! A single `.kiv` bundle is driven through every headline subsystem in one
//! lifecycle: logical collections, metadata `WHERE` predicates, MMR
//! diversity reranking, `int8` + 1-bit binary quantization, Ethiopic
//! (Amharic) lexical retrieval, exact page/line citations, ChaCha20-Poly1305
//! sealing/unsealing and Ed25519 chunk-level attestation. A concurrent
//! reader/writer phase proves the features compose without SQLite lock
//! contention.
//!
//! All vectors come from a deterministic offline hashing embedder, so the
//! suite has no network, model-download or ONNX-runtime dependency.

use std::path::Path;
use std::sync::Arc;

use kivara_core::filter::{MetadataFilter, Scalar};
use kivara_core::governance::{Governance, GovernanceError, KeyPair};
use kivara_core::lang_sandbox::{Script, amharic_starter_pack, detect_script, normalize_ethiopic};
use kivara_core::paths::{
    BRAND, DEFAULT_BUNDLE, LEGACY_EXTENSION, PRIMARY_EXTENSION, is_bundle, is_legacy_bundle,
    resolve_existing, with_primary_extension,
};
use kivara_core::search::SearchFilter;
use kivara_core::storage::{Options, Storage};
use kivara_core::{
    Chunk, DocKind, VaultParams, format_citation, is_sealed, seal_file, unseal_file,
};
use rusqlite::Connection;
use serde_json::{Value, json};

/// Stable model id for the f32/int8 lane.
const MODEL: &str = "anchor-matrix-v1";
/// Stable model id for the 1-bit lane (separate chunks, same bundle).
const BIN_MODEL: &str = "anchor-matrix-bin";
/// Embedding width used by the deterministic test embedder.
const DIM: usize = 64;

fn expect_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("expected success, got: {error:?}"),
    }
}

/// FNV-1a based deterministic, L2-normalized hashing vector.
fn embed(text: &str) -> Vec<f32> {
    let mut vector = vec![0.0f32; DIM];
    for token in text
        .split(|ch: char| !ch.is_alphanumeric())
        .filter(|token| token.chars().count() >= 2)
    {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for byte in token.to_lowercase().bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let bucket = (hash as usize) % DIM;
        let sign = if hash & (1 << 63) == 0 { 1.0 } else { -1.0 };
        vector[bucket] += sign;
    }
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in &mut vector {
            *value /= norm;
        }
    }
    vector
}

fn chunk(seq: usize, content: &str, metadata: Value) -> Chunk {
    Chunk {
        seq,
        content: content.to_string(),
        hierarchy_path: vec!["Guide".to_string(), "Retries".to_string()],
        heading_level: Some(2),
        char_len: content.chars().count(),
        token_estimate: content.chars().count().div_ceil(4),
        metadata,
    }
}

fn add_doc(storage: &Storage, path: &str, collection: &str, text: &str, chunks: Vec<Chunk>) {
    expect_ok(storage.add_document_in_collection(
        path,
        collection,
        DocKind::Markdown,
        text,
        &chunks,
    ));
}

fn policy_meta(year: i32) -> Value {
    json!({ "kind": "policy", "lang": "en", "year": year, "tier": "gold" })
}

/// Builds one bundle with five collections and mixed quantization encodings.
fn build_bundle(path: &Path) -> Arc<Storage> {
    let storage = Arc::new(expect_ok(Storage::open_with_options(
        path,
        Options {
            quantize_int8: true,
            max_hnsw_memory_bytes: None,
        },
    )));

    // `guide.md` carries a form feed, so chunk 3 lands on page 2 and every
    // chunk gets exact 1-based line provenance.
    let guide = "# Guide\n\nThe retry budget is five attempts per request.\nClients back off exponentially between tries.\n\x0c\nPage two explains privacy retention windows.\n";
    add_doc(
        &storage,
        "guide.md",
        "docs",
        guide,
        vec![
            chunk(
                0,
                "The retry budget is five attempts per request.",
                policy_meta(2024),
            ),
            chunk(
                1,
                "Clients back off exponentially between tries.",
                policy_meta(2024),
            ),
            chunk(
                2,
                "Page two explains privacy retention windows.",
                policy_meta(2024),
            ),
        ],
    );
    add_doc(
        &storage,
        "law.md",
        "legal",
        "Legal notice: an export permit is required for restricted data.\n",
        vec![chunk(
            0,
            "Legal notice: an export permit is required for restricted data.",
            json!({ "kind": "legal", "lang": "en", "year": 2021, "tier": "silver" }),
        )],
    );
    add_doc(
        &storage,
        "amharic.md",
        "am",
        "ሰላም ዓለም። የአማርኛ ፍለጋ ሙከራ፣ ውጤት አዎ፤\n",
        vec![chunk(
            0,
            "ሰላም ዓለም። የአማርኛ ፍለጋ ሙከራ፣ ውጤት አዎ፤",
            json!({ "kind": "note", "lang": "am", "year": 2024 }),
        )],
    );

    // Three near-identical notes + one outlier make MMR's effect observable.
    for (name, prefix) in [
        ("notes/a.md", "Doc A\n"),
        ("notes/b.md", "Doc B\n"),
        ("notes/c.md", "Doc C\n"),
    ] {
        let text = format!("{prefix}Retry budget is five attempts.\n");
        add_doc(
            &storage,
            name,
            "notes",
            &text,
            vec![chunk(
                0,
                "Retry budget is five attempts.",
                json!({ "kind": "note", "lang": "en", "year": 2022 }),
            )],
        );
    }
    add_doc(
        &storage,
        "notes/d.md",
        "notes",
        "Sourdough starter needs daily feeding and warmth.\n",
        vec![chunk(
            0,
            "Sourdough starter needs daily feeding and warmth.",
            json!({ "kind": "note", "lang": "en", "year": 2022 }),
        )],
    );

    // Binary-lane documents: distinct chunks that never receive an f32/i8
    // row, so `i8` and `bin1` encodings coexist inside the same file.
    for (name, text) in [
        ("bin/alpha.md", "Alpha binary vector sign packing.\n"),
        ("bin/beta.md", "Beta binary vector sign packing.\n"),
    ] {
        add_doc(
            &storage,
            name,
            "binary",
            text,
            vec![chunk(
                0,
                text.trim_end(),
                json!({ "kind": "binary", "lang": "en" }),
            )],
        );
    }

    // Persist deterministic vectors: int8 for the general lane, 1-bit for
    // the binary lane. Both write through the same transactional connection.
    let documents = expect_ok(storage.list_documents());
    for doc in &documents {
        for info in expect_ok(storage.document_chunks(&doc.path)) {
            if doc.path.starts_with("bin/") {
                expect_ok(storage.set_embedding_binary(info.id, BIN_MODEL, &embed(&info.content)));
            } else {
                expect_ok(storage.set_embedding(info.id, MODEL, &embed(&info.content)));
            }
        }
    }
    storage
}

#[test]
fn anchor_matrix_composes_every_feature_without_conflict() {
    let dir = expect_ok(tempfile::tempdir());
    let bundle = dir.path().join("anchor.kiv");
    let sealed = dir.path().join("anchor.sealed");
    let restored = dir.path().join("anchor-restored.kiv");
    let password = "anchor-matrix-pass-2026";

    let storage = build_bundle(&bundle);

    // --- collections -----------------------------------------------------
    let collections = expect_ok(storage.collections());
    for wanted in ["am", "binary", "docs", "legal", "notes"] {
        assert!(
            collections.iter().any(|name| name == wanted),
            "missing collection {wanted}: {collections:?}"
        );
    }
    assert_eq!(expect_ok(storage.stats()).schema_version, 8);

    // --- metadata WHERE filter (AND of equality + numeric comparison) -----
    let scoped = SearchFilter {
        collection: Some("docs".into()),
        metadata: Some(MetadataFilter::and(
            MetadataFilter::eq("kind", Scalar::String("policy".into())),
            MetadataFilter::gt("year", Scalar::Number(2023.0)),
        )),
        embedding_model: Some(MODEL.into()),
        ..SearchFilter::default()
    };
    let scoped_hits = expect_ok(storage.search_hybrid_with_boost(
        "retry budget",
        Some(&embed("retry budget")),
        20,
        Some(&scoped),
        true,
    ));
    assert!(
        !scoped_hits.is_empty(),
        "metadata WHERE filter removed all hits"
    );
    assert!(
        scoped_hits
            .iter()
            .all(|hit| hit.collection == "docs" && hit.metadata["kind"] == "policy")
    );
    assert!(
        scoped_hits
            .iter()
            .all(|hit| hit.document_path == "guide.md"),
        "a legal/amharic/note chunk leaked through the metadata predicate"
    );

    let legal_filter = SearchFilter {
        collection: Some("legal".into()),
        metadata: Some(MetadataFilter::eq("tier", Scalar::String("silver".into()))),
        ..SearchFilter::default()
    };
    let legal_hits = expect_ok(storage.search_hybrid_with_boost(
        "export permit",
        None,
        20,
        Some(&legal_filter),
        false,
    ));
    assert!(
        legal_hits.iter().any(|hit| hit.document_path == "law.md"),
        "metadata equality filter failed"
    );

    // --- MMR diversity reranking ----------------------------------------
    let mmr_filter = SearchFilter {
        collection: Some("notes".into()),
        embedding_model: Some(MODEL.into()),
        ..SearchFilter::default()
    };
    let query_vector = embed("Retry budget is five attempts");
    let plain = expect_ok(storage.search_hybrid_with_boost(
        "Retry budget is five attempts",
        Some(&query_vector),
        10,
        Some(&mmr_filter),
        false,
    ));
    let diverse = expect_ok(storage.search_hybrid_with_mmr(
        "Retry budget is five attempts",
        Some(&query_vector),
        10,
        Some(&mmr_filter),
        false,
        0.0,
    ));
    assert!(plain.len() >= 3, "MMR needs a candidate pool");
    assert_eq!(plain.len(), diverse.len());
    assert!(
        diverse
            .iter()
            .take(2)
            .any(|hit| hit.document_path == "notes/d.md"),
        "lambda=0 MMR should promote the outlier above near-duplicates: {:?}",
        diverse
            .iter()
            .map(|hit| &hit.document_path)
            .collect::<Vec<_>>()
    );

    // --- int8 + binary quantization in one file -------------------------
    let stats = expect_ok(storage.stats());
    let blob_bytes = expect_ok(storage.embedding_blob_bytes());
    let f32_bytes = stats.embeddings * (DIM as i64) * 4;
    assert!(
        blob_bytes < f32_bytes,
        "quantized blobs ({blob_bytes} B) must beat f32 ({f32_bytes} B)"
    );
    {
        let conn = expect_ok(Connection::open(&bundle));
        let i8: i64 = expect_ok(conn.query_row(
            "SELECT COUNT(*) FROM embeddings WHERE quantization = 'i8'",
            [],
            |row| row.get(0),
        ));
        let bin1: i64 = expect_ok(conn.query_row(
            "SELECT COUNT(*) FROM embeddings WHERE quantization = 'bin1'",
            [],
            |row| row.get(0),
        ));
        assert!(
            i8 > 0 && bin1 > 0,
            "both encodings must coexist: i8={i8} bin1={bin1}"
        );
    }
    let bin_filter = SearchFilter {
        embedding_model: Some(BIN_MODEL.into()),
        ..SearchFilter::default()
    };
    let bin_hits = expect_ok(storage.search_binary(
        &embed("Alpha binary vector sign packing"),
        5,
        Some(&bin_filter),
    ));
    assert!(
        !bin_hits.is_empty(),
        "1-bit Hamming search returned nothing"
    );
    assert_eq!(bin_hits[0].document_path, "bin/alpha.md");
    assert!(
        bin_hits[0].score > 0.7,
        "exact sign match should score near 1.0"
    );

    // --- Amharic / Ethiopic retrieval ------------------------------------
    let amharic = "ሰላም ዓለም";
    assert_eq!(detect_script(amharic), Script::Ethiopic);
    assert!(!normalize_ethiopic(amharic).is_empty());
    let am_hits =
        expect_ok(storage.search_lexical_lang("አማርኛ ፍለጋ", 5, Some(&amharic_starter_pack())));
    assert!(
        am_hits.iter().any(|hit| hit.document_path == "amharic.md"),
        "Ethiopic FTS5 retrieval failed: {am_hits:?}"
    );

    // --- exact page / line citations -------------------------------------
    // "privacy" occurs only in the chunk after the form feed, so a lexical
    // search isolates the page-2 provenance deterministically.
    let page_two = expect_ok(storage.search_lexical("privacy", 10, None));
    let located: Vec<_> = page_two
        .iter()
        .filter(|hit| hit.document_path == "guide.md")
        .collect();
    assert_eq!(located.len(), 1, "privacy must match only the page-2 chunk");
    let hit = located[0];
    assert_eq!(
        hit.page_number,
        Some(2),
        "form feed must produce a page-2 citation"
    );
    assert!(hit.line_start.is_some() && hit.line_end.is_some());
    let citation = format_citation(1, hit);
    assert!(citation.contains("p. 2"), "missing page: {citation}");
    assert!(
        citation.contains("lines ") || citation.contains("line "),
        "missing line: {citation}"
    );

    // --- concurrent readers + one writer: no SQLite contention -----------
    let mut readers = Vec::new();
    for worker in 0..6 {
        let shared = Arc::clone(&storage);
        readers.push(std::thread::spawn(move || {
            for round in 0..12 {
                let query = if worker % 2 == 0 {
                    "retry budget"
                } else {
                    "export permit"
                };
                let hits = expect_ok(shared.search_hybrid_with_boost(query, None, 5, None, true));
                let _ = expect_ok(shared.stats());
                if round == 0 {
                    assert!(hits.len() <= 5);
                }
            }
        }));
    }
    let writer = {
        let shared = Arc::clone(&storage);
        std::thread::spawn(move || {
            for index in 0..4 {
                let text = format!("Concurrent note {index}: quorum reads stay consistent.\n");
                add_doc(
                    &shared,
                    &format!("concurrent/{index}.md"),
                    "docs",
                    &text,
                    vec![chunk(0, text.trim_end(), policy_meta(2024))],
                );
            }
        })
    };
    for reader in readers {
        reader.join().expect("reader thread");
    }
    writer.join().expect("writer thread");
    assert!(expect_ok(storage.stats()).documents >= 12);

    // --- Ed25519 attestation survives the compose, detects tampering -----
    let key = expect_ok(KeyPair::generate());
    {
        let governance = Governance::new(&storage);
        expect_ok(governance.set_policy(kivara_core::BundlePolicy {
            bundle_id: "anchor-matrix".into(),
            allow_external_apis: false,
            ..kivara_core::BundlePolicy::default()
        }));
        let manifest = expect_ok(governance.sign(&key));
        assert_eq!(
            manifest.chunk_count as i64,
            expect_ok(storage.stats()).chunks
        );
        let report = expect_ok(governance.verify());
        assert_eq!(report.documents, manifest.documents.len());
    }

    // ChaCha20-Poly1305 sealing happens on a closed handle: checkpoint and
    // drop the Arc so the WAL is fully folded into the single file.
    expect_ok(storage.checkpoint());
    drop(storage);
    let sealed_info = expect_ok(seal_file(&bundle, &sealed, password, VaultParams::fast()));
    assert_eq!(sealed_info.version, kivara_core::SEAL_VERSION);
    let header = expect_ok(std::fs::read(&sealed));
    assert!(is_sealed(&header), "sealed container lost its magic header");
    let wrong = unseal_file(&sealed, &restored, "definitely-the-wrong-password");
    assert!(wrong.is_err(), "wrong password must be rejected");
    expect_ok(unseal_file(&sealed, &restored, password));

    // Signature + policy + chunk-level digest all survive encryption.
    let reopened = expect_ok(Storage::open(&restored));
    assert_eq!(expect_ok(reopened.stats()).schema_version, 8);
    let governance = Governance::new(&reopened);
    let report = expect_ok(governance.verify());
    assert!(report.documents > 0);
    assert!(!expect_ok(governance.policy()).allow_external_apis);
    drop(reopened);

    // Tamper directly with chunk text: the v2 BLAKE3 chunks_digest must
    // invalidate the attestation.
    {
        let conn = expect_ok(Connection::open(&restored));
        expect_ok(conn.execute("UPDATE chunks SET content = 'tampered' WHERE id = 1", []));
    }
    let tampered = expect_ok(Storage::open(&restored));
    let verdict = Governance::new(&tampered).verify();
    assert!(
        matches!(verdict, Err(GovernanceError::AttestationFailed)),
        "chunk-level tamper went undetected: {verdict:?}"
    );
}

#[test]
fn brand_is_consistent_and_legacy_bundles_still_open() {
    // Guards against `kivra` / `.kivra` product-name drift while keeping the
    // documented legacy-extension compatibility contract intact.
    assert_eq!(BRAND, "Kivara");
    assert_eq!(PRIMARY_EXTENSION, "kiv");
    assert_eq!(LEGACY_EXTENSION, "kivra");
    assert_eq!(DEFAULT_BUNDLE, "index.kiv");
    assert!(is_bundle(Path::new("knowledge.kiv")));
    assert!(is_bundle(Path::new("knowledge.kivra")));
    assert!(is_legacy_bundle(Path::new("old.KIVRA")));
    assert_eq!(
        with_primary_extension(Path::new("old.kivra")),
        std::path::PathBuf::from("old.kiv")
    );

    let dir = expect_ok(tempfile::tempdir());
    let legacy = dir.path().join("legacy.kivra");
    {
        let storage = expect_ok(Storage::open(&legacy));
        add_doc(
            &storage,
            "old.md",
            "default",
            "Legacy content still readable.\n",
            vec![chunk(0, "Legacy content still readable.", json!({}))],
        );
        expect_ok(storage.checkpoint());
    }
    // A `.kiv` request resolves to the existing `.kivra` sibling.
    let requested = dir.path().join("legacy.kiv");
    assert_eq!(resolve_existing(&requested), legacy);
    let opened = expect_ok(Storage::open(&requested));
    assert_eq!(expect_ok(opened.stats()).schema_version, 8);
    assert_eq!(expect_ok(opened.stats()).documents, 1);
}

#[test]
fn scoped_vector_search_binds_both_collection_and_model() {
    // Regression: `collection_clause` appends a `?2` placeholder, but the
    // count/dim/index helpers used to bind only `params![model]`. Any vector
    // search combining a collection scope with an embedding model failed with
    // `InvalidParameterCount(1, 2)`. Exercise all three fixed helpers.
    let dir = expect_ok(tempfile::tempdir());
    let bundle = dir.path().join("scoped.kiv");
    let storage = build_bundle(&bundle);
    let filter = SearchFilter {
        collection: Some("docs".into()),
        embedding_model: Some(MODEL.into()),
        ..SearchFilter::default()
    };
    let hits = expect_ok(storage.search_vector(&embed("retry budget"), 20, Some(&filter)));
    assert!(!hits.is_empty(), "scoped vector search returned nothing");
    assert!(hits.iter().all(|hit| hit.collection == "docs"));
    let persisted = expect_ok(storage.persist_vector_index_for(MODEL, Some("docs")));
    assert!(persisted > 0, "scoped HNSW build/persist failed");
}

#[test]
fn hit_json_stays_backward_compatible_without_locations() {
    let json = r#"{"chunk_id":1,"document_id":1,"document_path":"a.md","collection":"default","seq":0,"content":"hi","hierarchy_path":"","metadata":{},"score":0.5,"source":"hybrid"}"#;
    let hit: kivara_core::SearchHit = expect_ok(serde_json::from_str(json));
    assert_eq!(hit.page_number, None);
    assert_eq!(hit.line_start, None);
    assert_eq!(hit.line_end, None);
    assert_eq!(format_citation(1, &hit), "[1] a.md > -");
}
