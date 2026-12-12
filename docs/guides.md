# Guides

Architecture, deployment patterns and deep dives. For commands and flags, see the [CLI reference](cli-reference.md); for the short pitch and quickstart, see the [README](../README.md).

## Installing the language bindings

The CLI binaries ship on [GitHub Releases](https://github.com/kivara-rs/kivara/releases) via `install.sh` / `install.ps1`. As of v0.1.4 the Python, Node.js and Rust packages are **not yet published** to PyPI, npm or crates.io, so registry-style installs (`pip install kivara`, `npm install kivara`, `cargo add kivara-core`) will 404. Use the repository instead:

```sh
# Python (pyo3 + maturin; builds locally, needs a stable Rust toolchain)
pip install "git+https://github.com/kivara-rs/kivara#subdirectory=crates/kivara-py"

# Rust (adds kivara-core as a git dependency)
cargo add --git https://github.com/kivara-rs/kivara kivara-core

# Node.js (napi-rs; builds the native .node addon locally)
git clone https://github.com/kivara-rs/kivara.git
cd kivara/crates/kivara-node
npm install
npm run build
```

`npm run build` invokes `napi build --release --platform --binary-only`, which emits `kivara-node.<platform>-<arch>-<abi>.node` next to the hand-written `index.js` loader. From another project, `npm install ../kivara/crates/kivara-node` then makes `require('kivara')` resolve to that built addon.

## Architecture

![Architecture diagram](../assets/architecture.svg)

Kivara's workspace splits into focused crates:

| Crate | Responsibility |
|---|---|
| `kivara-core` | storage, chunkers, loaders, HNSW, entity graph, hybrid search, governance, federation, mesh, recipes, vault |
| `kivara-embed` | ONNX embeddings and reranking, remote provider adapters, offline fallbacks |
| `kivara-cli` | CLI, REST server, chat REPL, Studio UI, MCP server, watch, benchmarks |
| `kivara-py` | Python bindings (`pyo3` + `maturin`) |
| `kivara-node` | Node.js bindings (`napi-rs`) |
| `kivara-wasm` | browser/WASM target |

Ingestion is one stream: load → structure-aware chunk → sanitize → embed → quantize → link entities, committed as a single SQLite transaction. Retrieval fans out to FTS5 BM25, dense HNSW and multi-hop entity traversal, fuses ranks with Reciprocal Rank Fusion (k=60), applies an optional graph boost and MMR diversity pass, then returns `SearchHit`s with exact provenance.

### Inside a `.kiv` file

One SQLite database in WAL mode with `synchronous=NORMAL`, foreign keys enabled and additive schema migrations from v1 to v8. Legacy `.kivra` bundles open transparently.

| Table / structure | Contents |
|---|---|
| `documents`, `chunks` | BLAKE3-deduplicated documents, hierarchy path, JSON metadata, page/line provenance |
| `chunks_fts` | FTS5 external-content BM25 index kept in sync by triggers |
| `embeddings` | Binary vector blobs in `f32`, `i8` (int8) or `bin1` (1-bit) encoding |
| `vector_index` | Persisted pure-Rust HNSW graph in `KVHX` format with strict deserialization bounds |
| `entities`, `chunk_entities`, `cross_links` | Lightweight knowledge graph and read-only cross-bundle links |
| `snapshots`, `retrieval_recipes` | Time-travel state and versioned retrieval recipes with rollback |
| `media_assets` | Compressed blobs, header probes, synthetic hash-pattern thumbnails, captions and hashing vectors |
| `episodes` | Time-decayed agent memory |
| manifest, policy | Ed25519 signature, BLAKE3 `chunks_digest`, traveling `BundlePolicy` |

Every ingestion is atomic: any failure rolls back the whole operation.

## Embedding providers

`--provider onnx|gemini|openai|voyage|cohere|jina|ollama|hashing` (also accepted as `--embedder`, or via `KIVARA_EMBEDDER`). `AdaptiveFallbackEmbedder` falls back to the local deterministic provider when a remote endpoint is unreachable.

| Provider | Credentials / endpoint |
|---|---|
| `onnx` (local fastembed / BGE) | `KIVARA_MODEL_DIR`, `ORT_DYLIB_PATH` |
| `gemini` | `GEMINI_API_KEY` |
| `openai` | `OPENAI_API_KEY`, `KIVARA_REMOTE_ENDPOINT` |
| `voyage` | `VOYAGE_API_KEY` |
| `cohere` | `COHERE_API_KEY` |
| `jina` | `JINA_API_KEY` |
| `ollama` | `KIVARA_REMOTE_ENDPOINT` (default `http://localhost:11434/v1`) |
| `hashing` | none — deterministic and fully offline |

`KIVARA_HF_ENDPOINT` / `HF_ENDPOINT` (for example `https://hf-mirror.com`) routes model downloads through a mirror on restricted networks. `kivara cost` estimates tokens and API spend before ingestion.

## Federation, time travel and the mesh

```sh
# Query several bundles without merging their data or configs
kivara query "liability" --db main.kiv --link law.kiv --link notes.kiv

# Read-only historical search
kivara snapshot --db knowledge.kiv baseline --note "clean"
kivara query knowledge.kiv "policy" --as-of baseline

# Versioned retrieval recipes with rollback
kivara recipe knowledge.kiv --save '{"weights":{"lexical":0.3,"vector":0.6,"graph":0.1}}' --name precise
kivara recipe knowledge.kiv --list precise
kivara recipe knowledge.kiv --rollback precise --version 1

# Pure-Rust LAN exchange with signature verification
kivara mesh serve knowledge.kiv --key demo.key
kivara mesh fetch 127.0.0.1:48765 knowledge.kiv --output copy.kiv --trusted-key pub.hex
```

Multi-hop entity traversal (`max_hops` 1..=3) returns explained `Entity A → B → C` paths. Recipes carry a power-mode scheduler (`--power-mode battery|balanced|performance`). Federation is read-only linking, not sharding or distributed consensus.

## Security and governance

```sh
kivara keygen demo.key
kivara sign knowledge.kiv --key demo.key
kivara verify knowledge.kiv

kivara seal knowledge.kiv --password '...'
kivara unseal knowledge.kiv.sealed --password '...'

kivara policy knowledge.kiv --show
kivara policy knowledge.kiv --set '{"allow_external_apis":false,"allow_export":false}'
kivara sanitize knowledge.kiv
```

- **Sealed bundles** — Argon2id KDF + ChaCha20-Poly1305 AEAD with `zeroize` key wiping; a wrong password is rejected by authentication.
- **Attestation** — the v2 manifest signs a canonical JSON document including a streaming BLAKE3 digest over every chunk's content and provenance. Editing chunk text yields `GovernanceError::AttestationFailed`.
- **Traveling policies** — `allow_external_apis`, `allow_export`, `prohibited_topics`, `allowed_languages`, fact-check hints and per-agent `read`/`search`/`write`/`export`/`external_api` rules, enforced in `ask`, `mcp`, `query --agent` and the SDKs.
- **Prompt-injection defense** — `sanitize` scans stored chunks for adversarial instructions and control characters, assigns `trusted_local` / `untrusted_external`, and injects explicit trust markers into prompts and API responses.
- **Resource guards** — symlink/traversal protection, ingestion limits, strict `KVHX` deserialization bounds, request rate limiting, bounded bodies and connection caps.

See [SECURITY.md](../SECURITY.md) for the disclosure policy and threat model.

## Multilingual retrieval

Amharic / Ethiopic text is indexed with a dedicated FTS5 tokenizer configuration. Portable language packages use `.kiv-tune.json` and can be tuned against stored evaluation cases:

```sh
kivara lang-detect "የአማርኛ ፍለጋ"
kivara lang-pack --db knowledge.kiv --language am --output .kiv-tune.json
kivara lang-stats knowledge.kiv
kivara lang-inspect knowledge.kiv "የአማርኛ ፍለጋ" --expected docs/amharic.md
kivara lang-tune --db knowledge.kiv --language am
```

Language stats cover script detection, low-resource routing and retrieval counters surfaced in the Studio UI and bindings.

## Media assets

Kivara's focus is fast, single-file local document, code and multilingual RAG. The v0.1.x media path is an asset bridge, not a neural vision or audio model:

- `media-add` zlib-compresses raw file bytes, probes container headers for MIME, dimensions and duration, and derives a deterministic 32×32 PNG pattern from the content hash. No pixels, frames or audio samples are decoded, and no transcription is performed.
- `media-search` matches caller-supplied captions or transcripts plus a 16-byte content fingerprint through `HashingMultimodalEmbedder` (`kivara-multimodal-shared-v1`, 256 dims). Scores combine vector cosine (0.65) and caption token overlap (0.35); `--caption-only` skips the vector lane. Only public assets are searchable.
- An uncaptioned photograph will not match `"mountain"` by visual content. Local neural encoders are not shipped in v0.1.x.

## Engineering standards

Engine crates carry `#![forbid(unsafe_code)]`; non-test library code avoids `.unwrap()` / `.expect()` and uses strongly-typed `thiserror` errors. The `kivara-node` crate permits unsafe only where the `napi` macro expands to N-API calls.

Every module ships unit and integration tests. The Anchor Matrix suite (`crates/kivara-core/tests/anchor_matrix.rs`) verifies that collections, metadata filters, MMR, quantization, Amharic retrieval, exact citations, encryption and signing compose without SQLite contention; a separate stress suite covers WAL readers/writer, citation/HNSW sync and malformed inputs.

Mandatory gates:

```sh
cargo test --workspace
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check
cargo check -p kivara-wasm --target wasm32-unknown-unknown
```

## Launch assets

`assets/hero-banner.svg`, `assets/architecture.svg`, `assets/benchmarks.svg`, `website/index.html`, `demo/generate_demo.py` and `demo/record_demo.ps1` provide a static landing page and a reproducible offline demo. Messaging, release-notes draft and posting checklist are kept in [`.github/launch-notes.md`](../.github/launch-notes.md).
