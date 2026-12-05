//! Version-control-friendly snapshots, diffs and rollback payloads.
//!
//! A snapshot is a compact JSON document stored inside the `.kiv` bundle. It
//! captures document metadata and chunk text/metadata/hashes but deliberately
//! **not** embeddings, the FTS index, the HNSW graph or entity links — those
//! are derived artifacts that can be rebuilt (cheaply, thanks to the
//! content-addressed embedding cache) after a rollback.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// Version of the snapshot payload encoding.
pub const SNAPSHOT_FORMAT: u32 = 1;

/// One document as captured by a snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotDocument {
    /// Path key supplied at ingestion.
    pub path: String,
    /// Logical collection.
    pub collection: String,
    /// [`crate::chunker::DocKind`] string.
    pub kind: String,
    /// BLAKE3 hash of the original document text.
    pub blake3_hash: String,
    /// Original content length in bytes.
    pub byte_len: i64,
    /// Creation timestamp (unix seconds).
    pub created_at: i64,
    /// Last update timestamp (unix seconds).
    pub updated_at: i64,
}

/// One chunk as captured by a snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotChunk {
    /// Owning document path.
    pub document_path: String,
    /// Owning collection.
    pub collection: String,
    /// Position within the document.
    pub seq: i64,
    /// Chunk text.
    pub content: String,
    /// Joined heading hierarchy.
    pub hierarchy_path: String,
    /// ATX heading level, if any.
    pub heading_level: Option<i64>,
    /// Chunk metadata JSON (serialized as a string for compact storage).
    pub metadata: String,
    /// `public` or `private`.
    pub visibility: String,
    /// BLAKE3 hash of `content` — the healing/diff identity of a chunk.
    pub chunk_hash: String,
}

/// Complete snapshot payload stored as a BLOB in the `snapshots` table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotPayload {
    /// Payload format version.
    pub format: u32,
    /// Timestamp of capture (unix seconds).
    pub created_at: i64,
    /// Schema version of the source bundle.
    pub schema_version: u32,
    /// Captured documents.
    pub documents: Vec<SnapshotDocument>,
    /// Captured chunks.
    pub chunks: Vec<SnapshotChunk>,
}

impl SnapshotPayload {
    /// Creates an empty payload for the current schema.
    #[must_use]
    pub fn empty(created_at: i64, schema_version: u32) -> Self {
        Self {
            format: SNAPSHOT_FORMAT,
            created_at,
            schema_version,
            documents: Vec::new(),
            chunks: Vec::new(),
        }
    }

    /// Number of captured documents.
    #[must_use]
    pub fn document_count(&self) -> usize {
        self.documents.len()
    }

    /// Number of captured chunks.
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }
}

/// Lightweight metadata about a stored snapshot (no payload).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotInfo {
    /// Row id.
    pub id: i64,
    /// Unique name.
    pub name: String,
    /// Creation timestamp (unix seconds).
    pub created_at: i64,
    /// Optional human note.
    pub note: String,
    /// Documents captured.
    pub documents: usize,
    /// Chunks captured.
    pub chunks: usize,
    /// Serialized payload size in bytes.
    pub bytes: usize,
}

/// Structured difference between two bundles or two snapshots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleDiff {
    /// Label of the left (older) side.
    pub from_label: String,
    /// Label of the right (newer) side.
    pub to_label: String,
    /// `collection::path` keys present only on the right.
    pub added_documents: Vec<String>,
    /// `collection::path` keys present only on the left.
    pub removed_documents: Vec<String>,
    /// `collection::path` keys whose content hash changed.
    pub modified_documents: Vec<String>,
    /// Chunks present only on the right.
    pub added_chunks: usize,
    /// Chunks present only on the left.
    pub removed_chunks: usize,
    /// Chunks present on both sides with different content.
    pub modified_chunks: usize,
    /// Chunks whose metadata JSON changed.
    pub metadata_changes: usize,
    /// Chunks whose visibility tag changed.
    pub visibility_changes: usize,
}

impl BundleDiff {
    /// True when the two sides are identical.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.total_changes() == 0
    }

    /// Total number of documented changes (counts each chunk/document once).
    #[must_use]
    pub fn total_changes(&self) -> usize {
        self.added_documents.len()
            + self.removed_documents.len()
            + self.modified_documents.len()
            + self.added_chunks
            + self.removed_chunks
            + self.modified_chunks
    }
}

fn document_key(document: &SnapshotDocument) -> String {
    format!("{}::{}", document.collection, document.path)
}

fn chunk_key(chunk: &SnapshotChunk) -> String {
    format!(
        "{}::{}::{}",
        chunk.collection, chunk.document_path, chunk.seq
    )
}

/// Diffs two snapshot payloads deterministically (`from` = older).
#[must_use]
pub fn diff_payloads(
    from: &SnapshotPayload,
    to: &SnapshotPayload,
    from_label: &str,
    to_label: &str,
) -> BundleDiff {
    let old_docs: BTreeMap<String, &SnapshotDocument> = from
        .documents
        .iter()
        .map(|document| (document_key(document), document))
        .collect();
    let new_docs: BTreeMap<String, &SnapshotDocument> = to
        .documents
        .iter()
        .map(|document| (document_key(document), document))
        .collect();

    let old_keys: BTreeSet<&String> = old_docs.keys().collect();
    let new_keys: BTreeSet<&String> = new_docs.keys().collect();
    let added_documents: Vec<String> = new_keys
        .difference(&old_keys)
        .map(|key| (*key).clone())
        .collect();
    let removed_documents: Vec<String> = old_keys
        .difference(&new_keys)
        .map(|key| (*key).clone())
        .collect();
    let modified_documents: Vec<String> = new_keys
        .intersection(&old_keys)
        .filter(
            |key| match (old_docs.get(key.as_str()), new_docs.get(key.as_str())) {
                (Some(old), Some(new)) => old.blake3_hash != new.blake3_hash,
                _ => false,
            },
        )
        .map(|key| (*key).clone())
        .collect();

    let old_chunks: BTreeMap<String, &SnapshotChunk> = from
        .chunks
        .iter()
        .map(|chunk| (chunk_key(chunk), chunk))
        .collect();
    let new_chunks: BTreeMap<String, &SnapshotChunk> = to
        .chunks
        .iter()
        .map(|chunk| (chunk_key(chunk), chunk))
        .collect();
    let old_chunk_keys: BTreeSet<&String> = old_chunks.keys().collect();
    let new_chunk_keys: BTreeSet<&String> = new_chunks.keys().collect();

    let mut modified_chunks = 0usize;
    let mut metadata_changes = 0usize;
    let mut visibility_changes = 0usize;
    for key in new_chunk_keys.intersection(&old_chunk_keys) {
        let (Some(old), Some(new)) = (old_chunks.get(key.as_str()), new_chunks.get(key.as_str()))
        else {
            continue;
        };
        if old.chunk_hash != new.chunk_hash {
            modified_chunks += 1;
        }
        if old.metadata != new.metadata {
            metadata_changes += 1;
        }
        if old.visibility != new.visibility {
            visibility_changes += 1;
        }
    }

    BundleDiff {
        from_label: from_label.to_string(),
        to_label: to_label.to_string(),
        added_documents,
        removed_documents,
        modified_documents,
        added_chunks: new_chunk_keys.difference(&old_chunk_keys).count(),
        removed_chunks: old_chunk_keys.difference(&new_chunk_keys).count(),
        modified_chunks,
        metadata_changes,
        visibility_changes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(path: &str, hash: &str) -> SnapshotDocument {
        SnapshotDocument {
            path: path.into(),
            collection: "default".into(),
            kind: "markdown".into(),
            blake3_hash: hash.into(),
            byte_len: 10,
            created_at: 1,
            updated_at: 1,
        }
    }

    fn chunk(path: &str, seq: i64, content: &str, visibility: &str) -> SnapshotChunk {
        SnapshotChunk {
            document_path: path.into(),
            collection: "default".into(),
            seq,
            content: content.into(),
            hierarchy_path: String::new(),
            heading_level: None,
            metadata: "{}".into(),
            visibility: visibility.into(),
            chunk_hash: crate::healing::chunk_fingerprint(content),
        }
    }

    fn payload(documents: Vec<SnapshotDocument>, chunks: Vec<SnapshotChunk>) -> SnapshotPayload {
        SnapshotPayload {
            format: SNAPSHOT_FORMAT,
            created_at: 1,
            schema_version: 5,
            documents,
            chunks,
        }
    }

    #[test]
    fn identical_payloads_have_an_empty_diff() {
        let a = payload(
            vec![document("a.md", "h1")],
            vec![chunk("a.md", 0, "x", "public")],
        );
        let diff = diff_payloads(&a, &a, "a", "a");
        assert!(diff.is_empty());
        assert_eq!(diff.total_changes(), 0);
    }

    #[test]
    fn added_and_removed_documents_are_reported() {
        let a = payload(vec![document("a.md", "h1")], vec![]);
        let b = payload(vec![document("a.md", "h1"), document("b.md", "h2")], vec![]);
        let diff = diff_payloads(&a, &b, "a", "b");
        assert_eq!(diff.added_documents, vec!["default::b.md"]);
        assert!(diff.removed_documents.is_empty());
        let reverse = diff_payloads(&b, &a, "b", "a");
        assert_eq!(reverse.removed_documents, vec!["default::b.md"]);
    }

    #[test]
    fn modified_document_and_chunk_are_reported() {
        let a = payload(
            vec![document("a.md", "old-hash")],
            vec![chunk("a.md", 0, "old text", "public")],
        );
        let b = payload(
            vec![document("a.md", "new-hash")],
            vec![chunk("a.md", 0, "new text", "private")],
        );
        let diff = diff_payloads(&a, &b, "a", "b");
        assert_eq!(diff.modified_documents, vec!["default::a.md"]);
        assert_eq!(diff.modified_chunks, 1);
        assert_eq!(diff.visibility_changes, 1);
        assert_eq!(diff.total_changes(), 2);
    }

    #[test]
    fn added_removed_chunks_and_metadata_changes_are_counted() {
        let a = payload(
            vec![document("a.md", "h")],
            vec![chunk("a.md", 0, "same", "public")],
        );
        let mut changed_meta = chunk("a.md", 0, "same", "public");
        changed_meta.metadata = r#"{"tag":"x"}"#.into();
        let b = payload(
            vec![document("a.md", "h")],
            vec![changed_meta, chunk("a.md", 1, "extra", "public")],
        );
        let diff = diff_payloads(&a, &b, "a", "b");
        assert_eq!(diff.added_chunks, 1);
        assert_eq!(diff.modified_chunks, 0);
        assert_eq!(diff.metadata_changes, 1);
        assert_eq!(diff.total_changes(), 1);
    }

    #[test]
    fn payload_roundtrips_through_json() {
        let snapshot = payload(
            vec![document("a.md", "h")],
            vec![chunk("a.md", 0, "text", "private")],
        );
        let text = match serde_json::to_string(&snapshot) {
            Ok(text) => text,
            Err(error) => panic!("{error}"),
        };
        let decoded: SnapshotPayload = match serde_json::from_str(&text) {
            Ok(decoded) => decoded,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(decoded, snapshot);
        assert_eq!(decoded.document_count(), 1);
        assert_eq!(decoded.chunk_count(), 1);
    }
}
