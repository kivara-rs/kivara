//! Federation and governance end-to-end gates: v8 migration, attestation,
//! traveling policies, federation, binary quantization, time travel,
//! multi-hop graph, citations, recipe versioning and authenticated mesh
//! transfer.

use std::net::TcpListener;
use std::time::Duration;

use kivara_core::governance::{
    AgentAction, AgentPolicy, BundlePolicy, Governance, GovernanceError, KeyPair,
};
use kivara_core::quantize::{
    binary_similarity, decode_binary, encode_binary, hamming_distance, quantize_binary,
};
use kivara_core::recipes::{PowerMode, RecipeStore, RecipeWeights, RetrievalRecipe, SearchLane};
use kivara_core::storage::{Options, Storage};
use kivara_core::{Chunk, DocKind, LinkedBundles, SearchHit, SearchSource, format_citation};
use rusqlite::Connection;

fn expect_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("expected success, got: {error:?}"),
    }
}

fn chunk(seq: usize, text: &str) -> Chunk {
    Chunk {
        seq,
        content: text.to_string(),
        hierarchy_path: Vec::new(),
        heading_level: None,
        char_len: text.chars().count(),
        token_estimate: text.chars().count().div_ceil(4),
        metadata: serde_json::json!({}),
    }
}

fn add(storage: &Storage, path: &str, text: &str) {
    expect_ok(storage.add_document(path, DocKind::Text, text, &[chunk(0, text)]));
}

#[test]
fn schema_v7_migrates_additively_to_v8() {
    let dir = expect_ok(tempfile::tempdir());
    let path = dir.path().join("legacy.kiv");
    {
        let conn = expect_ok(Connection::open(&path));
        expect_ok(conn.execute_batch(
            "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             INSERT INTO meta VALUES ('schema_version', '7');
             CREATE TABLE documents (id INTEGER PRIMARY KEY, path TEXT, kind TEXT,
               blake3_hash TEXT, byte_len INTEGER, chunk_count INTEGER,
               created_at INTEGER, updated_at INTEGER, collection TEXT DEFAULT 'default');
             CREATE TABLE chunks (id INTEGER PRIMARY KEY, document_id INTEGER, seq INTEGER,
               content TEXT, char_len INTEGER, token_estimate INTEGER,
               hierarchy_path TEXT, heading_level INTEGER, metadata TEXT,
               visibility TEXT, trust_level TEXT DEFAULT 'trusted_local',
               provenance TEXT DEFAULT '', sanitized INTEGER DEFAULT 0);
             INSERT INTO documents (id, path, kind, blake3_hash, byte_len, chunk_count, created_at, updated_at)
               VALUES (1, 'old.md', 'text', 'hash', 9, 1, 1, 1);
             INSERT INTO chunks (id, document_id, seq, content, char_len, token_estimate, metadata)
               VALUES (1, 1, 0, 'legacy text', 11, 3, '{}');",
        ));
    }
    let storage = expect_ok(Storage::open(&path));
    let stats = expect_ok(storage.stats());
    assert_eq!(stats.schema_version, 8);
    assert_eq!(stats.documents, 1);
    assert_eq!(stats.chunks, 1);
    let conn = expect_ok(Connection::open(&path));
    for table in ["cross_links", "retrieval_recipes"] {
        let count: i64 = expect_ok(conn.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
            [table],
            |row| row.get(0),
        ));
        assert_eq!(count, 1, "table {table} was created");
    }
    let columns: Vec<String> = {
        let mut stmt = expect_ok(conn.prepare("PRAGMA table_info(chunks)"));
        let rows = expect_ok(stmt.query_map([], |row| row.get::<_, String>(1)));
        rows.map(expect_ok).collect()
    };
    assert!(columns.contains(&"line_start".to_string()));
    assert!(columns.contains(&"page_number".to_string()));
}

#[test]
fn ed25519_attestation_detects_tampering() {
    let dir = expect_ok(tempfile::tempdir());
    let bundle = dir.path().join("attested.kiv");
    let storage = expect_ok(Storage::open(&bundle));
    add(&storage, "note.md", "important signed content");
    let governance = Governance::new(&storage);
    let key = expect_ok(KeyPair::generate());
    let policy = BundlePolicy {
        bundle_id: "attested".into(),
        allow_external_apis: false,
        ..BundlePolicy::default()
    };
    expect_ok(governance.set_policy(policy));
    let manifest = expect_ok(governance.sign(&key));
    assert_eq!(manifest.documents.len(), 1);
    let report = expect_ok(governance.verify());
    assert_eq!(report.signer, key.public_hex);
    assert_eq!(report.chunks, 1);

    let conn = expect_ok(Connection::open(&bundle));
    expect_ok(conn.execute("UPDATE chunks SET content = 'tampered'", []));
    drop(conn);
    assert!(matches!(
        governance.verify(),
        Err(GovernanceError::AttestationFailed)
    ));
}

#[test]
fn traveling_policy_blocks_external_apis_and_exports() {
    let storage = expect_ok(Storage::open_in_memory());
    add(&storage, "private.md", "restricted material");
    let governance = Governance::new(&storage);
    let policy = BundlePolicy {
        version: 1,
        bundle_id: "restricted-doc".into(),
        allow_external_apis: false,
        allow_export: false,
        prohibited_topics: vec!["secret project".into()],
        allowed_languages: vec!["english".into()],
        fact_check_hints: vec!["check sources".into()],
        agents: vec![AgentPolicy::new("mcp", true, false, false)],
    };
    expect_ok(governance.set_policy(policy));
    assert!(matches!(
        governance.enforce("cli", AgentAction::ExternalApi, None),
        Err(GovernanceError::PolicyDenied { .. })
    ));
    assert!(
        governance
            .enforce("cli", AgentAction::Search, Some("normal question"))
            .is_ok()
    );
    assert!(
        governance
            .enforce("cli", AgentAction::Search, Some("about the secret project"))
            .is_err()
    );
    assert!(matches!(
        governance.enforce("mcp", AgentAction::Search, None),
        Err(GovernanceError::PolicyDenied { .. })
    ));
}

#[test]
fn linked_bundles_query_without_merging_data() {
    let dir = expect_ok(tempfile::tempdir());
    let main_path = dir.path().join("main.kiv");
    let law_path = dir.path().join("law.kiv");
    add(
        &expect_ok(Storage::open(&main_path)),
        "a.md",
        "shared retrieval subject",
    );
    add(
        &expect_ok(Storage::open(&law_path)),
        "b.md",
        "shared retrieval statute",
    );
    let federation = expect_ok(LinkedBundles::open(
        &main_path,
        std::slice::from_ref(&law_path),
    ));
    assert_eq!(federation.len(), 2);
    let hits = expect_ok(federation.search("shared retrieval", None, 6, None, "cli"));
    assert!(hits.iter().any(|hit| hit.alias == "primary"));
    assert!(hits.iter().any(|hit| hit.alias == "law"));
    let main_stats = expect_ok(expect_ok(Storage::open(&main_path)).stats());
    let law_stats = expect_ok(expect_ok(Storage::open(&law_path)).stats());
    assert_eq!(main_stats.documents, 1);
    assert_eq!(law_stats.documents, 1);
}

#[test]
fn binary_quantization_compresses_and_preserves_ranking() {
    let vector: Vec<f32> = (0..256)
        .map(|index| (index as f32 - 128.0) / 128.0)
        .collect();
    let blob = encode_binary(&vector);
    assert_eq!(blob.len(), 4 + 4 * 8);
    assert!(
        blob.len() * 10 < vector.len() * 4 * 2,
        "at least 95% smaller"
    );
    let (dim, words) = expect_ok(decode_binary(&blob));
    assert_eq!(dim, 256);
    assert_eq!(hamming_distance(&words, &quantize_binary(&vector)), 0);
    let close = quantize_binary(&[1.0, 2.0, 3.0, 4.0]);
    let far = quantize_binary(&[-1.0, -2.0, -3.0, -4.0]);
    assert!(
        expect_ok(binary_similarity(&close, &close, 4))
            > expect_ok(binary_similarity(&close, &far, 4))
    );

    // In-bundle roundtrip: binary rows survive reopen and rank by Hamming.
    let dir = expect_ok(tempfile::tempdir());
    let path = dir.path().join("binary.kiv");
    let storage = expect_ok(Storage::open_with_options(
        &path,
        Options {
            quantize_int8: false,
            max_hnsw_memory_bytes: None,
        },
    ));
    add(&storage, "a.md", "binary searchable content");
    let id = expect_ok(storage.document_chunks("a.md"))[0].id;
    expect_ok(storage.set_embedding_binary(id, "binary-test", &vector));
    let hits = expect_ok(storage.search_binary(&vector, 1, None));
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].chunk_id, id);
    let reopened = expect_ok(Storage::open(&path));
    assert_eq!(expect_ok(reopened.search_binary(&vector, 1, None)).len(), 1);
}

#[test]
fn time_travel_query_is_read_only() {
    let storage = expect_ok(Storage::open_in_memory());
    add(&storage, "old.md", "original queryable content");
    expect_ok(storage.create_snapshot("before", "baseline"));
    add(&storage, "new.md", "recently added different content");
    let historical = expect_ok(storage.search_as_of("before", "queryable", 5));
    assert_eq!(historical.len(), 1);
    assert_eq!(historical[0].document_path, "old.md");
    let live = expect_ok(storage.search_lexical("different", 5, None));
    assert_eq!(live.len(), 1);
    assert!(storage.search_as_of("missing", "anything", 5).is_err());
    assert_eq!(expect_ok(storage.stats()).documents, 2);
}

#[test]
fn multi_hop_graph_paths_are_explained() {
    let storage = expect_ok(Storage::open_in_memory());
    add(
        &storage,
        "a.md",
        "Alpha Corp works with Beta Labs on retrieval.",
    );
    add(
        &storage,
        "b.md",
        "Beta Labs collaborates with Gamma Institute on graphs.",
    );
    let adjacency = expect_ok(storage.entity_adjacency());
    let seeds = vec!["alpha corp".to_string()];
    let paths = expect_ok(storage.multi_hop_paths(&seeds, 2, 10));
    assert!(!paths.is_empty());
    assert!(paths.iter().all(|path| path.hops <= 2));
    assert!(
        paths
            .iter()
            .all(|path| path.explanation.contains("via chunk"))
    );
    assert!(!adjacency.is_empty());
}

#[test]
fn exact_page_and_line_citations_surface_in_hits() {
    let text = "title line\nsecond line\ntarget phrase here\nfourth line\n";
    let storage = expect_ok(Storage::open_in_memory());
    expect_ok(storage.add_document(
        "guide.md",
        DocKind::Text,
        text,
        &[chunk(0, "target phrase here"), chunk(1, "fourth line")],
    ));
    let hits = expect_ok(storage.search_lexical("target", 5, None));
    assert_eq!(hits.len(), 1);
    let hit = &hits[0];
    assert_eq!(hit.line_start, Some(3));
    assert_eq!(hit.line_end, Some(3));
    let citation = format_citation(1, hit);
    assert!(citation.contains("guide.md"));
    assert!(citation.contains("line 3"));
}

#[test]
fn recipes_version_and_roll_back() {
    let storage = expect_ok(Storage::open_in_memory());
    let store = RecipeStore::new(&storage);
    let mut recipe = RetrievalRecipe::new("hybrid");
    recipe.weights = RecipeWeights {
        lexical: 0.5,
        vector: 0.5,
        graph: 0.0,
    };
    expect_ok(store.save(recipe));
    let mut second = expect_ok(store.active("hybrid"));
    second.weights = RecipeWeights {
        lexical: 0.1,
        vector: 0.9,
        graph: 0.0,
    };
    expect_ok(store.save(second));
    assert_eq!(expect_ok(store.versions("hybrid")), vec![1, 2]);
    let rolled = expect_ok(store.rollback("hybrid", 1));
    assert_eq!(rolled.version, 3);
    assert_eq!(expect_ok(store.active("hybrid")).version, 3);

    let plan = rolled.plan_for(PowerMode::Battery);
    assert_eq!(plan.lanes, vec![SearchLane::Lexical]);
    assert!(!plan.needs_vector());
    assert_eq!(rolled.plan_for(PowerMode::Performance).graph_hops, 3);
}

#[test]
fn mesh_bundle_transfer_verifies_signature() {
    let dir = expect_ok(tempfile::tempdir());
    let source = dir.path().join("shared.kiv");
    std::fs::write(&source, b"signed bundle bytes").expect("write source");
    let key = expect_ok(KeyPair::generate());
    let listener = expect_ok(TcpListener::bind("127.0.0.1:0"));
    let peer = expect_ok(listener.local_addr());
    let shared = vec![("shared.kiv".to_string(), source.clone())];
    let signing = key.signing.clone();
    let server = std::thread::spawn(move || {
        expect_ok(kivara_core::mesh::serve_once(
            &listener,
            "test-node",
            &shared,
            &signing,
        ));
    });
    let destination = dir.path().join("received.kiv");
    let trusted = expect_ok(kivara_core::mesh::parse_public_key(&key.public_hex));
    let (verified, bytes) = expect_ok(kivara_core::mesh::fetch_bundle(
        peer,
        "shared.kiv",
        Some(&trusted),
        &destination,
        Duration::from_secs(2),
    ));
    assert_eq!(bytes, 19);
    assert_eq!(verified, trusted);
    assert_eq!(
        std::fs::read(&destination).expect("read"),
        b"signed bundle bytes"
    );
    server.join().expect("server");
}

#[test]
fn federated_policy_denial_is_typed() {
    let dir = expect_ok(tempfile::tempdir());
    let primary = dir.path().join("p.kiv");
    let linked = dir.path().join("l.kiv");
    add(
        &expect_ok(Storage::open(&primary)),
        "a.md",
        "primary content",
    );
    let second = expect_ok(Storage::open(&linked));
    add(&second, "b.md", "linked content");
    let policy = BundlePolicy {
        bundle_id: "restricted".into(),
        agents: vec![AgentPolicy::new("cli", true, false, false)],
        ..BundlePolicy::default()
    };
    expect_ok(Governance::new(&second).set_policy(policy));
    let federation = expect_ok(LinkedBundles::open(&primary, &[linked]));
    assert!(matches!(
        federation.search("content", None, 5, None, "cli"),
        Err(error) if error.to_string().contains("federated access denied")
    ));
}

#[test]
fn search_hit_json_backward_compatible_without_locations() {
    let json = r#"{"chunk_id":1,"document_id":1,"document_path":"a.md","collection":"default","seq":0,"content":"x","hierarchy_path":"","metadata":{},"score":0.5,"source":"lexical"}"#;
    let hit: SearchHit = expect_ok(serde_json::from_str(json));
    assert_eq!(hit.line_start, None);
    assert_eq!(hit.source, SearchSource::Lexical);
}
