//! Multi-process / multi-connection SQLite hardening for one `.kiv` bundle.
//!
//! Two real deployment shapes are exercised:
//!
//! * several independent `Storage` handles (each with its own SQLite
//!   connection) reading and writing at the same time;
//! * several **separate OS processes** sharing the same file, mimicking
//!   `kivara serve` + `kivara mcp` running side by side.
//!
//! Every writer goes through `add_document`, which commits one atomic
//! transaction, so a killed process can only leave a complete document (or
//! none) on disk. The assertions are behavioural: no `SQLITE_BUSY`, no
//! `database is locked`, and `PRAGMA integrity_check` stays `ok`.

#![cfg(feature = "sqlite")]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use kivara_core::storage::Storage;
use kivara_core::{Chunk, DocKind};
use rusqlite::Connection;

const CHILD_ENV: &str = "KIVARA_WAL_CHILD";
const BUNDLE_ENV: &str = "KIVARA_WAL_BUNDLE";
const ROLE_ENV: &str = "KIVARA_WAL_ROLE";
const CHILD_TEST: &str = "separate_os_processes_share_one_bundle_child";

fn expect_ok<T, E: std::fmt::Debug>(result: std::result::Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("expected success, got: {error:?}"),
    }
}

fn chunk(content: &str) -> Chunk {
    Chunk {
        seq: 0,
        content: content.to_owned(),
        hierarchy_path: vec!["Concurrency".to_string(), "Guide".to_string()],
        heading_level: Some(2),
        char_len: content.chars().count(),
        token_estimate: (content.chars().count() / 4).max(1),
        metadata: serde_json::json!({ "kind": "text", "lang": "en" }),
    }
}

fn document(seed: usize) -> (String, String) {
    let text =
        format!("# Quorum {seed}\n\nThe quorum ledger records a signed read for marker{seed}.\n");
    (format!("wal/{seed}.md"), text)
}

fn add_document(storage: &Storage, seed: usize) -> kivara_core::Result<()> {
    let (path, text) = document(seed);
    storage.add_document(&path, DocKind::Markdown, &text, &[chunk(text.trim_end())])?;
    Ok(())
}

fn assert_no_busy(failures: &[String]) {
    assert!(
        failures.is_empty(),
        "concurrent access must never surface SQLITE_BUSY / database is locked: {failures:#?}"
    );
}

fn assert_integrity(path: &Path) {
    let conn = expect_ok(Connection::open(path));
    let result: String = expect_ok(conn.query_row("PRAGMA integrity_check", [], |row| row.get(0)));
    assert_eq!(
        result, "ok",
        "a killed or contended writer must not corrupt the file"
    );
}

fn reads(storage: &Storage, rounds: usize) -> Vec<String> {
    let mut failures = Vec::new();
    for round in 0..rounds {
        let query = format!("quorum marker{}", round % 8);
        if let Err(error) = storage.search_lexical(&query, 8, None) {
            failures.push(format!("lexical: {error:#}"));
        }
        if let Err(error) = storage.stats() {
            failures.push(format!("stats: {error:#}"));
        }
    }
    failures
}

fn writes(storage: &Storage, count: usize, offset: usize) -> Vec<String> {
    let mut failures = Vec::new();
    for index in 0..count {
        if let Err(error) = add_document(storage, offset + index) {
            failures.push(format!("write {}: {error:#}", offset + index));
        }
    }
    failures
}

#[test]
fn concurrent_storage_connections_read_and_write_without_sqlite_busy() {
    let dir = expect_ok(tempfile::tempdir());
    let bundle = dir.path().join("connections.kiv");
    let seed_store = expect_ok(Storage::open(&bundle));
    expect_ok(add_document(&seed_store, 0));
    drop(seed_store);

    let writer = {
        let bundle = bundle.clone();
        std::thread::spawn(move || {
            let storage = expect_ok(Storage::open(&bundle));
            writes(&storage, 12, 100)
        })
    };
    let mut readers = Vec::new();
    for _ in 0..3 {
        let bundle = bundle.clone();
        readers.push(std::thread::spawn(move || {
            let storage = expect_ok(Storage::open(&bundle));
            reads(&storage, 40)
        }));
    }

    assert_no_busy(&expect_ok(writer.join()));
    for reader in readers {
        assert_no_busy(&expect_ok(reader.join()));
    }

    let final_store = expect_ok(Storage::open(&bundle));
    let stats = expect_ok(final_store.stats());
    assert!(
        stats.documents >= 13,
        "every committed write must survive: {stats:?}"
    );
    assert_integrity(&bundle);
}

/// Runs only inside a spawned child process; see the parent test below.
#[test]
fn separate_os_processes_share_one_bundle_child() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    let bundle = PathBuf::from(std::env::var(BUNDLE_ENV).expect("child bundle path"));
    let role = std::env::var(ROLE_ENV).expect("child role");
    let storage = expect_ok(Storage::open(&bundle));
    let failures = match role.as_str() {
        "writer" => writes(&storage, 8, 200),
        "reader" => reads(&storage, 60),
        other => panic!("unknown child role: {other}"),
    };
    assert_no_busy(&failures);
}

#[test]
fn separate_os_processes_share_one_bundle() {
    let dir = expect_ok(tempfile::tempdir());
    let bundle = dir.path().join("processes.kiv");
    let seed_store = expect_ok(Storage::open(&bundle));
    expect_ok(add_document(&seed_store, 0));
    drop(seed_store);

    let exe = expect_ok(std::env::current_exe());
    let spawn = |role: &'static str| -> std::process::Child {
        expect_ok(
            Command::new(&exe)
                .args(["--exact", CHILD_TEST, "--nocapture"])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .env(CHILD_ENV, "1")
                .env(BUNDLE_ENV, &bundle)
                .env(ROLE_ENV, role)
                .spawn(),
        )
    };

    // One writer + two readers are genuinely different OS processes, each
    // with its own SQLite connection to the very same `.kiv` file.
    let writer = spawn("writer");
    let reader_a = spawn("reader");
    let reader_b = spawn("reader");
    for (role, child) in [
        ("writer", writer),
        ("reader-a", reader_a),
        ("reader-b", reader_b),
    ] {
        let output = expect_ok(child.wait_with_output());
        assert!(
            output.status.success(),
            "{role} child failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let final_store = expect_ok(Storage::open(&bundle));
    let stats = expect_ok(final_store.stats());
    assert_eq!(
        stats.documents, 9,
        "all 8 child writes plus the seed must be committed"
    );
    assert_integrity(&bundle);
}

/// A write transaction that is rolled back leaves no partial document.
#[test]
fn rolled_back_ingest_leaves_no_partial_document() {
    let dir = expect_ok(tempfile::tempdir());
    let bundle = dir.path().join("atomic.kiv");
    let storage = expect_ok(Storage::open(&bundle));
    expect_ok(add_document(&storage, 1));

    let invalid = Chunk {
        seq: 0,
        content: String::new(),
        hierarchy_path: vec![],
        heading_level: None,
        char_len: 0,
        token_estimate: 0,
        metadata: serde_json::json!({}),
    };
    let (path, text) = document(2);
    let result = storage.add_document(&path, DocKind::Markdown, &text, &[invalid]);
    assert!(
        result.is_err(),
        "invalid chunk must fail the whole transaction"
    );

    let stats = expect_ok(storage.stats());
    assert_eq!(
        stats.documents, 1,
        "a failed ingest must not leave a partial document"
    );
    assert_integrity(&bundle);
}
