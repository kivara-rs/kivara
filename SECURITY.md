# Kivara Security Model

Kivara is an embedded, single-file engine: the trust boundary is the
filesystem. A `.kiv` file may come from anywhere (sync services, downloads,
agents), and ingestion inputs may come from untrusted users. Five
production hardening guarantees enforce that boundary, each backed by tests.

## 1. Symlink & Path-Traversal Guard (`kivara-core/src/loader.rs`)

- `collect_files` walks with **`follow_links(false)`**, so symlinked
  directories are never traversed.
- Every accepted file is **canonicalized** and must remain inside the
  canonical ingestion root; a symlink (or junction) pointing outside the
  root is rejected and counted, never followed.
- Backed by `symlinked_file_outside_root_is_rejected` and
  `symlinked_directory_outside_root_is_not_followed`.

## 2. Resource & OOM DoS Limits (`IngestLimits`)

| Bound | Default | Enforced |
|---|---|---|
| `max_file_bytes` | 50 MB | before reading (file-size check) |
| `max_text_chars` | 8M chars | after extraction, before chunking |
| `max_chunks_per_document` | 4,096 | after chunking, in the pipeline |

Oversized inputs fail **per-file** (the rest of the batch is unaffected) and
never allocate proportional memory. Backed by
`oversized_file_is_rejected_by_limits` and `oversized_text_is_rejected_by_limits`.

## 3. Strict KVHX Deserialization Bounds (`kivara-core/src/vector_index.rs`)

The HNSW binary format is treated as untrusted input. Before any allocation,
`HnswIndex::decode` validates:

- magic header and format version,
- dimension `1..=65,536`,
- **node count ≤ blob capacity** (`blob.len() / minimum-node-bytes`), so a
  forged `node_count = 0xFFFFFFFF` header cannot trigger a multi-gigabyte
  allocation;
- every neighbor-list length ≤ node count **before** its `Vec` allocation,
- neighbor ids in range, no self-references, no trailing bytes.

Backed by `decode_rejects_allocation_bomb_headers_safely`,
`decode_rejects_bad_dimension_and_oversized_neighbor_lists`,
`decode_rejects_corrupt_blobs`.

## 4. Studio UI CSRF / DNS-Rebinding Protection (`kivara-cli/src/ui_server.rs`)

- A **per-session bearer token** (hex-encoded BLAKE3 over unpredictable
  entropy) is generated at startup and printed in the tokenized URL:
  `http://127.0.0.1:7878/?token=<token>`.
- **Host header validation**: only `127.0.0.1`, `localhost` and `[::1]` are
  accepted. A DNS-rebinding hostname resolving to loopback is rejected with
  **403**.
- **All `/api/*` endpoints require the session token** (query parameter or
  `X-Kivara-Token` header): missing → **401**, wrong → **403**. The token also
  blocks cross-origin form/fetch CSRF, which cannot read the tokenized URL.
- The Studio SPA attaches the token from its own URL to every API call.
- Backed by `security_verdict_matrix`, `loopback_hosts_only`, and the live
  `live_server_requires_session_token_and_loopback_host` integration test.

## 5. Graph Integrity on Document Delete (`kivara-core/src/storage.rs`)

`delete_document` / `delete_document_in_collection` run in one transaction:

1. document row deleted → FK cascade removes chunks, embeddings,
   `chunk_entities` edges; FTS5 triggers remove index entries;
2. **orphaned `entities` rows are pruned** (`NOT EXISTS` on remaining edges);
3. the cached **HNSW graph is invalidated** so the next vector search
   rebuilds without the deleted chunks.

Backed by `delete_prunes_orphaned_entities_and_invalidates_index`.

## Collection isolation

Schema v4 scopes every document to a logical `collection` (default
`"default"`, `UNIQUE(collection, path)`). A collection-scoped
`SearchFilter` never returns chunks from another collection in **any** lane
(lexical BM25, HNSW vector, or knowledge-graph boost), and per-collection
statistics are computed from collection-filtered joins. Backed by
`collections_isolate_documents_and_searches` and
`metadata_filter_restricts_lanes_without_leaking_tenants`.

## Reporting

Please report suspected vulnerabilities privately to the maintainers rather
than opening a public issue.
