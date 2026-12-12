**SQLite for AI agents: a single-file, offline-first hybrid RAG and vector knowledge engine in safe Rust.**

![Kivara: single-file RAG in safe Rust](assets/hero-banner.svg)

[![Release](https://img.shields.io/github/v/release/kivara-rs/kivara)](https://github.com/kivara-rs/kivara/releases)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](LICENSE-MIT)
[![Rust 2024](https://img.shields.io/badge/rust-2024-orange)](Cargo.toml)
[![Unsafe code forbidden](https://img.shields.io/badge/unsafe--code-forbidden-green)](Cargo.toml)

Kivara puts documents, BM25 full-text search, a pure-Rust HNSW vector index, an entity graph, snapshots, a traveling policy and Ed25519 attestation into one portable `.kiv` file. No server, no daemon, no YAML. Copy the file, sync it, ship it.

- **Hybrid retrieval**: BM25 + HNSW + multi-hop graph, RRF-fused, with MMR reranking and exact page/line citations.
- **Offline by default**: local ONNX embeddings, deterministic hashing fallback, eight opt-in remote providers.
- **Local control**: ChaCha20-Poly1305 sealed bundles, policy enforcement and prompt-injection sanitization.
- **No unsafe code**: `#![forbid(unsafe_code)]`, typed `thiserror` errors and no panicking unwraps in library code.

[CLI reference](docs/cli-reference.md) · [Guides](docs/guides.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md)

## Install

```sh
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/kivara-rs/kivara/main/install.sh | sh

# Windows PowerShell
irm https://raw.githubusercontent.com/kivara-rs/kivara/main/install.ps1 | iex
```

Both installers detect OS/arch, verify SHA-256 against the release's `SHA256SUMS.txt`, and add `kivara` to PATH idempotently. On Windows, `kivara.exe` is a CLI tool: run it from PowerShell or Terminal, not by double-clicking it in Explorer.

From source (CLI): `cargo install --path crates/kivara-cli`

### Publishing status (v0.1.6)

CLI binaries and prebuilt Python wheels are on [GitHub Releases](https://github.com/kivara-rs/kivara/releases). **The packages are not on PyPI, npm or crates.io yet**, so `pip install kivara`, `npm install kivara` and `cargo add kivara-core` will 404.

#### Python: install the prebuilt wheel

Pick the wheel for your Python version and platform, then install it by URL. No Rust toolchain is needed.

```sh
pip install https://github.com/kivara-rs/kivara/releases/download/v0.1.6/<wheel-filename>
```

| Python | Linux x86_64 | macOS arm64 | Windows x64 |
|---|---|---|---|
| 3.11 | `kivara-0.1.6-cp311-cp311-manylinux_2_38_x86_64.whl` | `kivara-0.1.6-cp311-cp311-macosx_11_0_arm64.whl` | `kivara-0.1.6-cp311-cp311-win_amd64.whl` |
| 3.12 | `kivara-0.1.6-cp312-cp312-manylinux_2_38_x86_64.whl` | `kivara-0.1.6-cp312-cp312-macosx_11_0_arm64.whl` | `kivara-0.1.6-cp312-cp312-win_amd64.whl` |
| 3.13 | `kivara-0.1.6-cp313-cp313-manylinux_2_38_x86_64.whl` | `kivara-0.1.6-cp313-cp313-macosx_11_0_arm64.whl` | `kivara-0.1.6-cp313-cp313-win_amd64.whl` |

If you already have a stable Rust toolchain on `PATH`, you can build the extension from source instead:

```sh
pip install "git+https://github.com/kivara-rs/kivara#subdirectory=crates/kivara-py"
```

#### Rust and Node.js

```sh
# Rust: engine crate as a git dependency
cargo add --git https://github.com/kivara-rs/kivara kivara-core

# Node.js: builds the native .node addon locally (needs Rust + Node >= 18)
git clone https://github.com/kivara-rs/kivara.git
cd kivara/crates/kivara-node
npm install
npm run build
```

Node consumers can then install the local package with `npm install ../kivara/crates/kivara-node`. Registry publishing comes in a later release.

## 30-second quickstart

No network, no model download, no API key. The `hashing` embedder works immediately.

```sh
kivara init knowledge.kiv
kivara add knowledge.kiv ./docs --recursive --embedder hashing
kivara query knowledge.kiv "How do retries work?" --top-k 5
kivara ui knowledge.kiv --open
```

```
#1 [hybrid] score=0.0328 [TRUSTED LOCAL] [1] docs/reliability.md > Reliability / Retry budget (lines 3-8)
#2 [hybrid] score=0.0315 [TRUSTED LOCAL] [2] docs/architecture.md > Privacy boundary (p. 2, lines 17-25)
```

Also available: `kivara chat knowledge.kiv` (terminal REPL), `kivara serve knowledge.kiv --port 8080 --token secret` (REST), and `kivara init --interactive` (guided setup).

**See it in action**: offline ingest, hybrid search with exact citations and the interactive SVG knowledge graph:

![Kivara live demo](assets/demo.gif)

## Every surface, same engine

**Python**: install a prebuilt wheel from the [table above](#python-install-the-prebuilt-wheel). Search releases the GIL.

```python
from kivara import Kivara
db = Kivara("knowledge.kiv")
db.add("./docs", recursive=True)
for hit in db.query("retry budget", top_k=5):
    print(hit["score"], hit["source"], hit["document"], hit["hierarchy"])
db.close()
```

**Node.js**: napi-rs bindings on a libuv worker pool. Build the addon as shown in [Install](#install), then run `npm install ../kivara/crates/kivara-node`:

```js
const { Kivara } = require('kivara');
const db = new Kivara('knowledge.kiv');
await db.add('./docs', true);
console.log(await db.query('retry budget', 5));
```

**Rust**: `cargo add --git https://github.com/kivara-rs/kivara kivara-core`. Add `kivara-embed` for the offline hashing embedder:

```rust
use kivara_core::{
    chunker::{Chunker, DocKind, TextChunker},
    citation::format_citation,
    search::SearchFilter,
    storage::Storage,
};
use kivara_embed::{EmbeddingProvider, HashingEmbedder};

let db = Storage::open("knowledge.kiv")?;
let text = std::fs::read_to_string("notes.md")?;
let chunks = TextChunker::new().chunk(&text)?;
db.add_document("notes.md", DocKind::Text, &text, &chunks)?;

let embedder = HashingEmbedder::new(HashingEmbedder::DEFAULT_DIM)?;
let mut vectors = embedder.embed(&["retry budget"])?;
let vector = vectors.pop().ok_or("no vector")?;
let filter = SearchFilter {
    document_path: None,
    collection: None,
    metadata: None,
    embedding_model: Some(embedder.model_name().to_string()),
    metric: None,
};
for (index, hit) in db
    .search_hybrid("retry budget", Some(&vector), 5, Some(&filter))?
    .iter()
    .enumerate()
{
    println!("{} score={:.6}", format_citation(index + 1, hit), hit.score);
}
```

**MCP**: JSON-RPC 2.0 over stdio (`kivara mcp knowledge.kiv`). Tools include `kivara_search`, `kivara_ingest` and `kivara_stats`; resources are `kivara://documents` and `kivara://entities`. Bundle policy is enforced here too.

**REST**: token-authenticated `tiny_http` server with rate limits and bounded bodies:

```sh
kivara serve knowledge.kiv --port 8080 --token secret
curl -s -X POST http://127.0.0.1:8080/v1/query \
  -H 'Authorization: Bearer secret' -H 'Content-Type: application/json' \
  -d '{"query":"retries","top_k":5}'
```

Request and response details: [CLI reference → REST API](docs/cli-reference.md#rest-api).

## Measured performance

![Kivara benchmarks](assets/benchmarks.svg)

`kivara bench --chunks 2000 --queries 300 --seed 42 --quantize` on Windows 11, x86_64, release build. The deterministic hashing embedder isolates the engine from model inference. Corpus: 334 documents, 2,004 chunks, 300 queries.

| Lane | p50 | p99 | Throughput |
|---|---|---|---|
| Lexical (FTS5) | 1.41 ms | 2.55 ms | 678/s |
| Vector (HNSW) | 912 µs | 1.77 ms | 1,030/s |
| Hybrid | 3.27 ms | 5.70 ms | 295/s |

Ingestion: 2,004 chunks in 0.1 s (19,055 chunks/s). Quantization is measured as Recall@10 / MRR@10 against exact f32 top-10 over the same corpus and scan path:

| Encoding | Bytes / 256-dim vector | Storage saved | Recall@10 | MRR@10 |
|---|---|---|---|---|
| `f32` | 1,024 B | baseline | 1.0000 | 1.0000 |
| `int8` | 264 B | −74.2% | 0.9880 | 1.0000 |
| `binary 1-bit` | 36 B | −96.5% | 0.0040 | 0.0133 |

Binary sign packing needs dense, zero-centred learned embeddings; on sparse hashing vectors it collapses to near-random ranking, so `int8` is the low-risk default. A million-vector corpus stays flat in memory through a bounded paged cache and streaming exact top-k.

## One file, by design

Ingestion is one stream: load → structure-aware chunk → sanitize → embed → quantize → link entities. The whole stream commits as one SQLite transaction. Retrieval fans out to BM25, dense HNSW and the multi-hop graph, fuses ranks with RRF (k=60), then applies graph boost, MMR and exact-provenance `SearchHit`s.

The `.kiv` bundle is a WAL-mode SQLite database with additive schema migrations (v1 → v8) and atomic ingestion. It holds deduplicated documents and chunks with hierarchy and page/line provenance, an FTS5 index, `f32`/`int8`/`bin1` vector blobs, a persisted pure-Rust HNSW graph, entity/cross-link tables, snapshots, retrieval recipes, media assets, decaying agent memory, and a signed manifest with a BLAKE3 chunk digest. Legacy `.kivra` files open transparently.

- **Encryption**: `seal` and `unseal` use Argon2id + ChaCha20-Poly1305 with key zeroization.
- **Attestation**: Ed25519 signs the canonical manifest, including a chunk-level BLAKE3 digest. Edited chunks fail verification.
- **Policy**: `BundlePolicy` carries API/export rules, prohibited topics, allowed languages and per-agent permissions, enforced in CLI, MCP and SDKs.
- **Trust markers**: sanitizer output and signed provenance flow into prompts and API responses. Resource guards cover traversal, body size, rate limits and deserialization bounds. See [SECURITY.md](SECURITY.md).

## Documentation

- [CLI reference](docs/cli-reference.md): command families, query flags, REST endpoints, chat REPL, MCP tools and import formats.
- [Guides](docs/guides.md): embedding providers, architecture, federation, time travel, mesh, media scope and language sandboxes.
- [Contributing](CONTRIBUTING.md): engineering standards and verification gates.

## License

Dual-licensed under [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE), at your option.
