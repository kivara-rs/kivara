# Kivara

```
╔══════════════════════════════════════════════════════════════════════════╗
║  ▚ kivara — ultra-fast, single-file embedded RAG engine                   ║
║  one portable .kiv file · zero config · 100% local · unsafe-code-free  ║
╚══════════════════════════════════════════════════════════════════════════╝
```

**Kivara** (`.kiv` file format) is a production-grade, embedded
Retrieval-Augmented Generation engine written in pure safe Rust. Text, vectors,
the FTS5 full-text index, the HNSW graph, a knowledge graph, snapshots,
governance policy and cryptographic attestation all live in **one SQLite-backed
file** you can copy, sync, version and ship like any document.

![Kivara hero banner](assets/hero-banner.svg)

- **One file, zero config** — no server, no daemon, no YAML.
- **True hybrid retrieval** — BM25 + HNSW + multi-hop entity graph, fused with
  Reciprocal Rank Fusion, then MMR / cross-encoder reranked.
- **Offline-first** — local ONNX embeddings by default, 8 provider adapters,
  deterministic hashing fallback, no API key required.
- **Sovereign by design** — ChaCha20-Poly1305 sealed bundles, Ed25519
  attestation, traveling policies, prompt-injection sanitization.
- **Memory-safe by construction** — `#![forbid(unsafe_code)]`, zero
  `.unwrap()` / `.expect()` in library crates, typed `thiserror` errors.

---

## Install

One line, with SHA-256 verification against the release's `SHA256SUMS.txt`.
Nothing is installed if verification fails.

```sh
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/kivara-rs/kivara/main/install.sh | sh

# Windows PowerShell
irm https://raw.githubusercontent.com/kivara-rs/kivara/main/install.ps1 | iex
```

> On Windows, `kivara.exe` is a CLI tool: run it from PowerShell/Terminal, not by double-clicking it in Explorer.

Both installers detect OS/arch, download the matching release asset, verify the
checksum, and add `kivara` to PATH idempotently. Overrides: `KIVARA_VERSION`,
`KIVARA_REPO`, `KIVARA_INSTALL_DIR`, `KIVARA_DOWNLOAD_BASE` (PowerShell:
`-Version`, `-Repo`, `-InstallDir`, `-DownloadBase`).

From source:

```sh
cargo install --path crates/kivara-cli
cargo test --workspace
```

---

## 60-second quickstart

No network, no model download, no API key — the `hashing` embedder and offline
answer mode work immediately.

```sh
kivara init knowledge.kiv
kivara add knowledge.kiv ./docs --recursive --embedder hashing
kivara query knowledge.kiv "How do retries work?" --top-k 5
kivara stats knowledge.kiv

kivara chat knowledge.kiv          # interactive REPL with exact citations
kivara serve knowledge.kiv --port 8080 --token secret   # JSON REST API
kivara ui knowledge.kiv --open     # visual Studio
```

Every hit carries an exact `[n] doc > section (page/line)` citation plus a
trust/provenance marker:

```
#1 [hybrid] score=0.0328 [TRUSTED LOCAL] [1] docs/reliability.md > Reliability / Retry budget (lines 3-8)
#2 [hybrid] score=0.0315 [TRUSTED LOCAL] [2] docs/architecture.md > Page two: privacy boundary (p. 2, lines 17-25)
```

A guided wizard is available with `kivara init --interactive` (language focus,
embedding provider, quantization).

### Media scope (v0.1.x) — honest by design

Kivara's core strength is **ultra-fast, single-file local document, code and
multilingual RAG in pure safe Rust**. Media support in v0.1.x is deliberately
an asset bridge, not a vision/audio model:

- `media-add` zlib-compresses the raw file bytes, probes container headers for
  MIME/dimensions/duration, and writes a deterministic 32×32 PNG *pattern*
  derived from the content hash (not a decoded preview).
- Audio/video duration and video `segments` are header estimates; no pixels,
  frames or audio samples are decoded, and no transcription is performed.
- `media-search` matches **caller-supplied captions/transcripts** plus a
  16-byte content fingerprint through `HashingMultimodalEmbedder`
  (`kivara-multimodal-shared-v1`, 256 dims). An uncaptioned photograph will not
  match `"mountain"` by visual content. Search scores combine vector cosine
  (0.65) and caption token overlap (0.35); `--caption-only` skips the vector
  lane. Only public assets are searchable.
- Local neural vision/audio encoders (CLIP/SigLIP-style images, Whisper-style
  transcription) are planned for **v0.2.0**. Names such as
  `kivara-clip-shared-v1` were removed from the language router because they
  described no loaded model.

---

## CLI surface

`kivara --help` lists ~40 subcommands. Grouped by purpose:

| Family | Commands |
|---|---|
| **Core** | `init` · `add` · `query` · `stats` · `delete` · `collections` · `doctor --repair` · `migrate` · `brand` |
| **Ergonomics** | `serve` (REST) · `chat` (REPL) · `ui --open` (Studio) · `watch` (live indexing) · `mcp` (JSON-RPC stdio) |
| **Answers** | `ask` (OpenAI-compatible chat) · `cost` (token/API estimate) |
| **Retrieval tuning** | `metric` · `eval-add/list/remove/eval` · `annotate` / `annotations` · `observability` · `cache-stats` · `export-html` |
| **Snapshots** | `snapshot` · `snapshots` · `diff` · `rollback` |
| **Migration** | `import` (JSONL / CSV / ChromaDB) |
| **Security** | `seal` · `unseal` · `sanitize` · `keygen` · `sign` · `verify` · `policy` |
| **Governance / retrieval recipes** | `recipe --save/--list/--rollback` · `mesh serve` · `mesh fetch` |
| **Media (v0.1.x scope) & memory** | `media-add/list/search/info` — compressed blobs, header probes, caption/hashing retrieval (no decoding or neural vision/ASR) · `remember` · `recall` · `prune` |
| **Language sandboxes** | `lang-detect` · `lang-pack` · `lang-stats` · `lang-inspect` · `lang-tune` |
| **Benchmarks** | `bench --chunks ... --queries ...` · `bench --scale 100000` · `bench --quantize[=int8\|binary]` (Recall@10/MRR@10 + byte savings) |

Global: `--password` (or `KIVARA_PASSWORD`) opens sealed bundles.

### Query flags that matter

```sh
kivara query knowledge.kiv "topic" \
  --top-k 8 --collection tenant-a --mmr-lambda 0.35 \
  --link law.kiv --link notes.kiv \      # federated, no data merge
  --as-of before-demo \                  # read-only time travel
  --power-mode battery \                 # battery | balanced | performance
  --recipe my-recipe --agent analyst     # versioned recipe + policy check
```

`--no-vector`, `--no-rerank`, `--no-graph-boost` disable individual lanes.
`--quantize int8` on `init`/`add` gives ~75% smaller blobs with measured
0.9880 Recall@10. `kivara add ... --quantize binary` packs vectors to 1 bit
(~96.5% smaller) with Hamming scoring, but only makes sense for dense learned
embeddings — on hashing vectors it measures 0.0040 Recall@10 (see benchmarks).

---

## `kivara serve` — token-authenticated REST API

Built on `tiny_http` with a per-client token bucket, active-connection cap,
bounded POST bodies (1 MiB) and CORS preflight.

```sh
kivara serve knowledge.kiv --port 8080 --bind 127.0.0.1 --token secret
# or KIVARA_SERVE_TOKEN; a random hex token is generated if omitted
```

| Method | Path | Auth | Body |
|---|---|---|---|
| `GET` | `/v1/health` | public | — |
| `GET` | `/v1/stats` | bearer | — |
| `POST` | `/v1/ingest` | bearer | `{"text":"...","name":"doc.md","collection":"docs"}` or `{"path":"./docs","recursive":true}` |
| `POST` | `/v1/query` | bearer | `{"query":"...","top_k":5,"collection":"docs","mmr_lambda":0.35}` |
| `POST` | `/v1/ask` | bearer | `{"question":"...","endpoint":"http://localhost:11434/v1","model":"llama3.2"}` |

Auth accepts `Authorization: Bearer <token>` or `X-Kivara-Token`. Responses
include both `data` and `results` aliases for Qdrant-style clients. Each hit
contains `page_number`, `line_start`, `line_end`, a formatted `citation`,
`trust_level` and `trust_marker`.

```sh
curl -s http://127.0.0.1:8080/v1/health

curl -s -X POST http://127.0.0.1:8080/v1/query \
  -H 'Authorization: Bearer secret' -H 'Content-Type: application/json' \
  -d '{"query":"How do retries work?","top_k":5}'
```

`/v1/ask` uses `build_secure_prompt` with trust markers and calls any
OpenAI-compatible chat endpoint (`KIVARA_CHAT_ENDPOINT` or the request's
`endpoint`). If no LLM is reachable it degrades to a deterministic offline
extractive answer — the API never fails because a local model is missing.
Pass `"extractive": true` to force offline mode.

---

## `kivara chat` — interactive terminal REPL

```sh
kivara chat knowledge.kiv --top-k 5 --embedder hashing
```

```
kivara› How do retries work?
  [1] docs/reliability.md > Reliability / Retry budget | p.1 L3-8
  [2] docs/api.md > Public API / Error codes | p.1 L12-20
kivara› /stats          # documents, chunks, vectors, entities, file size
kivara› /sources        # list sources from the last answer
kivara› /lang am        # pin a language (bare /lang clears it)
kivara› /history        # show the conversation so far
kivara› /quit
```

Short anaphoric follow-ups ("why?", "and that?") inherit the previous question,
so multi-turn exploration feels natural. Citations are exact
`[n] doc > section | page/line` strings.

---

## Studio UI, MCP and bindings

- **`kivara ui --open`** — self-contained single-page explorer on
  `http://127.0.0.1:7878` (no external assets). Stats cards, side-by-side
  BM25 / Vector / Graph lanes, chunk inspector, entity graph, exact location
  badges, CSRF/DNS-rebinding protection, per-client rate limiting.
- **`kivara mcp`** — JSON-RPC 2.0 over stdio. Tools: `kivara_search`,
  `kivara_ingest`, `kivara_stats`; resources `kivara://documents`,
  `kivara://entities`. Traveling `BundlePolicy` is enforced here too.
- **Rust** — `kivara_core::storage::Storage` + `kivara_core::pipeline`.
- **Python** (`pyo3`/`maturin`, GIL released around search & embedding):
  ```python
  from kivara import Kivara
  db = Kivara("knowledge.kiv")
  db.add("./docs", recursive=True)
  for hit in db.query("retries", top_k=5):
      print(hit["score"], hit["citation"], hit["document"])
  ```
- **Node.js** (`napi-rs`, libuv worker pool):
  ```js
  const { Kivara } = require('kivara');
  const db = new Kivara('knowledge.kiv');
  await db.add('./docs', true);
  console.log(await db.query('retries', 5));
  ```
- **WASM** — `cargo check -p kivara-wasm --target wasm32-unknown-unknown`.

---

## Architecture

![Kivara architecture](assets/architecture.svg)

Ingestion is one stream: **load → structure-aware chunk → sanitize → embed →
quantize → link entities**, committed as a single SQLite transaction. Retrieval
fans out: BM25 (FTS5) + dense HNSW + multi-hop graph → **RRF fusion (k=60)** →
graph boost → MMR / rerank → `SearchHit` with exact provenance.

### The `.kiv` file

One SQLite database in WAL mode, `synchronous=NORMAL`, foreign keys on,
**schema v8** with additive migrations from v1. Legacy `.kivra` bundles still
open transparently; `kivara migrate` renames them to `.kiv` (keeping a backup).

| Table | Contents |
|---|---|
| `documents` / `chunks` | BLAKE3-deduplicated docs, hierarchy, JSON metadata, page/line provenance |
| `chunks_fts` | FTS5 external-content BM25 index, synced by triggers |
| `embeddings` | binary blobs in `f32`, `i8` (int8) or `bin1` (1-bit) encoding |
| `vector_index` | persisted pure-Rust HNSW graph (`KVHX` format) |
| `entities` / `chunk_entities` / `cross_links` | knowledge graph + cross-bundle links |
| `snapshots` / `retrieval_recipes` | time-travel state and versioned recipes with rollback |
| `media_assets` | compressed binary assets, header probes, synthetic thumbnails, captions and hashing vectors |
| `episodes` | decaying agent memory |
| manifest / policy | Ed25519 signature, BLAKE3 `chunks_digest`, `BundlePolicy` |

All ingestion is atomic: any failure rolls back the whole operation.

---

## Measured benchmarks

![Kivara benchmarks](assets/benchmarks.svg)

`kivara bench --chunks 2000 --queries 300 --seed 42 --quantize` on Windows 11 /
x86_64 release build (v0.1.1; deterministic hashing embedder isolates the
engine, not model inference). 334 documents / 2,004 chunks / 300 queries:

```
ingestion     2,004 chunks in 0.1 s →  19,055 chunks/s ·  5.6 MB/s
embedding     2,004 vectors in 0.2 s →  11,074 vectors/s
hnsw build    2,004 nodes in 0.7 s

lane                p50          p95          p99        qps
lexical          1.41 ms      2.02 ms      2.55 ms       678/s
vector (HNSW)      912 µs      1.29 ms      1.77 ms     1,030/s
hybrid           3.27 ms      3.93 ms      5.70 ms       295/s
hybrid+graph     3.31 ms      4.27 ms      5.86 ms       292/s
```

Quantization tradeoff, measured as Recall@10 / MRR@10 against exact f32
brute-force top-10 over the **same** corpus and scan path (so HNSW approximation
does not contaminate the measurement):

| Encoding | Bytes / 256-dim vector | Reduction | Recall@10 | MRR@10 | Scan p50 | Scan p99 |
|---|---|---|---|---|---|---|
| `f32` | 1,024 B | — | 1.0000 | 1.0000 | 4.49 ms | 6.64 ms |
| `int8` | 264 B | −74.2% | 0.9880 | 1.0000 | 4.33 ms | 5.90 ms |
| `binary 1-bit` | 36 B | −96.5% | **0.0040** | **0.0133** | 3.63 ms | 4.87 ms |

**Read the binary row carefully.** Sign packing works well for dense,
zero-centred learned embeddings; on Kivara's sparse hashing vectors almost all
sign bits agree, so Hamming ranking collapses to near-random. Binary mode is an
opt-in edge experiment, not a free speedup. `int8` is the low-risk default.

Multimodal ingestion handled **100,002 chunks in ~21 s**. A bounded-RAM LRU page cache and
streaming exact top-k keep memory flat on million-vector corpora.

Reproduce: `kivara bench --chunks 2000 --queries 300 --seed 42 --quantize`,
`kivara bench --scale 100000`.

---

## Security, governance and sovereignty

- **Sealed bundles** — `kivara seal / unseal` uses Argon2id KDF +
  ChaCha20-Poly1305 AEAD with `zeroize` key wiping. Wrong password is rejected
  by authentication, not by a crash.
- **Ed25519 attestation** — `keygen` / `sign` / `verify`. The v2 manifest
  signs a canonical JSON document including a streaming BLAKE3 `chunks_digest`
  over every chunk's content and provenance, so editing chunk text directly
  yields `GovernanceError::AttestationFailed`.
- **Traveling policies** — `BundlePolicy` stores `allow_external_apis`,
  `allow_export`, `prohibited_topics`, `allowed_languages`, fact-check hints and
  per-agent `read/search/write/export/external_api` rules. Enforcement happens
  in `ask`, `mcp`, `query --agent` and the SDKs.
  ```sh
  kivara policy knowledge.kiv --show
  kivara policy knowledge.kiv --set '{"allow_external_apis":false,"allow_export":false}'
  ```
- **Prompt-injection defense** — `kivara sanitize` scans stored chunks for
  adversarial instructions and control characters, assigns
  `trusted_local` / `untrusted_external`, and injects explicit trust markers
  into prompts and API responses.
- **Resource guards** — symlink/traversal protection, ingestion limits, strict
  KVHX deserialization bounds, request rate limiting, bounded bodies and
  connection caps. See [SECURITY.md](SECURITY.md).

---

## Federation, time travel and the mesh

```sh
# Query several bundles without merging their data or configs
kivara query "liability" --db main.kiv --link law.kiv --link notes.kiv

# Read-only historical search
kivara snapshot --db knowledge.kiv baseline --note "clean"
kivara query knowledge.kiv "policy" --as-of baseline

# Versioned retrieval recipes with rollback
kivara recipe knowledge.kiv --save '{"name":"precise","weights":{"lexical":0.3,"vector":0.6,"graph":0.1}}'
kivara recipe knowledge.kiv --list precise
kivara recipe knowledge.kiv --rollback precise --version 1

# Pure-Rust LAN P2P exchange with signature verification
kivara mesh serve knowledge.kiv --key demo.key
kivara mesh fetch 127.0.0.1:48765 knowledge.kiv --output copy.kiv --trusted-key pub.hex
```

Multi-hop graph traversal (`max_hops` 1..=3) returns explained
`Entity A → B → C` paths. Recipes carry a power-mode scheduler
(`--power-mode battery|balanced|performance`).

---

## Embedding providers

`--provider onnx|gemini|openai|voyage|cohere|jina|ollama|hashing` (also
`--embedder` / `KIVARA_EMBEDDER`). `AdaptiveFallbackEmbedder` falls back to the
local deterministic provider when a remote endpoint is unreachable.

| Provider | Env |
|---|---|
| `onnx` (local fastembed / BGE) | `KIVARA_MODEL_DIR`, `ORT_DYLIB_PATH` |
| `gemini` | `GEMINI_API_KEY` |
| `openai` | `OPENAI_API_KEY`, `KIVARA_REMOTE_ENDPOINT` |
| `voyage` | `VOYAGE_API_KEY` |
| `cohere` | `COHERE_API_KEY` |
| `jina` | `JINA_API_KEY` |
| `ollama` | `KIVARA_REMOTE_ENDPOINT` (default `http://localhost:11434/v1`) |
| `hashing` | none — deterministic, fully offline |

`KIVARA_HF_ENDPOINT` / `HF_ENDPOINT` (e.g. `https://hf-mirror.com`) routes
model downloads through a mirror for restricted networks. `kivara cost`
estimates tokens and API spend before ingestion.

---

## Migration bridges

```sh
kivara import --db knowledge.kiv records.jsonl
kivara import --db knowledge.kiv export.csv --format csv \
  --text-column body --metadata-columns "year,author" --delimiter ","
kivara import --db knowledge.kiv ./chroma-export --format chroma
```

The ChromaDB reader is pure `rusqlite` — no Python required. JSONL accepts
`{"text": ..., "metadata": ...}` per line. Every import is transactional.

---

## Collections, metadata filters and languages

```sh
kivara add knowledge.kiv ./tenant-a --collection tenant-a
kivara query knowledge.kiv "revenue" --collection tenant-a
kivara collections knowledge.kiv
kivara delete "docs/old.md" --db knowledge.kiv --collection tenant-a
```

Rich `MetadataFilter` predicates (`and`, `eq`, `gt`, `in`, `contains`, …) apply
to every retrieval lane. Amharic / Ethiopic FTS5 is supported with
`amharic_starter_pack()`, `.kiv-tune.json` portable language packages and
`lang-tune` grid search over stored eval cases.

---

## Engineering standards

- `#![forbid(unsafe_code)]` in all engine crates; zero `.unwrap()` /
  `.expect()` in non-test library code; strongly-typed `thiserror` errors.
- Zero-copy `&str` / slice / streaming-iterator style; `Send + Sync` engine.
- Every module ships unit and integration tests; the **Anchor Matrix**
  (`crates/kivara-core/tests/anchor_matrix.rs`) verifies that collections,
  metadata filters, MMR, int8/binary quantization, Amharic retrieval, exact
  citations, ChaCha20 encryption and Ed25519 signing compose without SQLite
  concurrency contention.
- Mandatory gates:
  ```sh
  cargo test --workspace
  cargo clippy --all-targets -- -D warnings
  cargo fmt --all -- --check
  cargo check -p kivara-wasm --target wasm32-unknown-unknown
  ```

## Workspace

| Crate | Purpose |
|---|---|
| `crates/kivara-core` | storage · chunkers · loaders · HNSW · graph · hybrid search · governance · federation · mesh · recipes · vault |
| `crates/kivara-embed` | ONNX embeddings & reranking (`onnx`) + remote adapters (`remote`) + offline fallbacks (`mock`) |
| `crates/kivara-cli` | all CLI surfaces: init/add/query, REST, chat, Studio, MCP, watch, bench, governance |
| `crates/kivara-py` | Python bindings via `pyo3` + `maturin` |
| `crates/kivara-node` | Node.js bindings via `napi-rs` |
| `crates/kivara-wasm` | browser/WASM target |

## Launch assets

`assets/hero-banner.svg`, `assets/architecture.svg`, `assets/benchmarks.svg`,
`website/index.html`, `demo/generate_demo.py`, `demo/record_demo.ps1` and
[LAUNCH_KIT.md](LAUNCH_KIT.md) ship a ready-to-publish landing page and a
reproducible offline demo recording.

```sh
python demo/generate_demo.py --run     # build corpus + run every offline command
powershell -ExecutionPolicy Bypass -File demo/record_demo.ps1
```

## Roadmap

All eleven phases are complete: foundation → ONNX/HNSW → bindings/Studio →
MCP/quantization/ask → collections/security → doctor/chaos/CI → multimodal &
language sandboxes → episodic memory → multi-cloud/security hardening →
governance/federation/mesh → anchor stability audit, `serve`/`chat`, installers
and launch pack.

License: MIT OR Apache-2.0 (dual-licensed; see `LICENSE-MIT` /
`LICENSE-APACHE`).
