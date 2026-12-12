# Kivara Launch Kit

> Everything needed to publish, demo and discuss Kivara v0.1.6.
> Keep the tone technical, honest and specific. No "revolutionary" claims,
> unverifiable benchmarks or competitor trash-talk.

---

## 1. Positioning

**One-liner**

> Kivara is a fast, single-file embedded RAG engine in safe Rust. BM25, HNSW,
> a knowledge graph and governance all live in one portable `.kiv` file.

**Elevator pitch (30 seconds)**

Most RAG applications glue together a vector database, a keyword index, a
graph store and a policy layer, then deploy and operate all of them. Kivara
puts the whole stack in one SQLite file. You run `kivara add knowledge.kiv
./docs` and get hybrid search, exact page/line citations, encryption and
Ed25519 tamper detection, with no server, config or cloud requirement.
Engine crates use `forbid(unsafe_code)`. The same file works from the CLI, a
REST API, an MCP agent, Python, Node.js and WASM.

**Three messages, in priority order**

1. **One file.** Portable, copyable, versionable, shippable. Zero config.
2. **Real retrieval quality.** BM25, HNSW and a multi-hop graph, RRF-fused,
   with MMR and exact citations, not just vector similarity.
3. **Local control.** Offline-first, encrypted, signed, policy-carrying Rust
   with `forbid(unsafe_code)` in the engine crates.

**What we do not claim**

- "Faster than every vector database." We publish measured, reproducible
  numbers for a defined corpus and hardware, nothing more.
- "Production-ready for distributed clusters." Kivara is embedded and
  single-writer. Federation links bundles read-only; it is not sharding.
- "100% recall." Quantization trades a small, measurable amount of recall for
  storage savings. The Anchor Matrix suite checks composition, not perfect
  recall.
- "Local CLIP or Whisper vision/transcription." v0.1.x media assets are
  compressed blobs with header probes and caption/hashing retrieval. Neural
  vision and audio encoders are planned for v0.2.0, so do not imply they ship.

---

## 2. Asset inventory

| File | Purpose | Notes |
|---|---|---|
| `assets/hero-banner.svg` | Social card / README hero / OG image source | 1600×620, self-contained, dark |
| `assets/architecture.svg` | Architecture diagram for README, blog, docs | 1600×940 |
| `assets/benchmarks.svg` | Benchmark dashboard | 1400×940, all numbers reproducible |
| `website/index.html` | Landing page | Static, no build step, no external assets; references `../assets/*.svg` |
| `README.md` | Primary docs | Positioning, quickstart, measured benchmarks |
| `docs/cli-reference.md`, `docs/guides.md` | Deep reference | CLI, APIs, providers, federation, security |
| `.github/launch-notes.md` | This file | Messaging, posts, checklist |
| `install.sh` / `install.ps1` | One-line installers | SHA-256 verified, idempotent PATH |
| `.github/workflows/release.yml` | Release artifacts | 5 CLI archives, 9 Python wheels + `SHA256SUMS.txt` |
| `demo/generate_demo.py` | Offline demo corpus + command scripts | stdlib only, deterministic |
| `demo/record_demo.ps1` | Terminal recording | Produces `demo.cast`, `transcript.txt`, optional GIF |
| `SECURITY.md`, `CONTRIBUTING.md` | Trust & contribution docs | Link from the landing page footer |

The one-line installers, landing page and README are pinned to
`kivara-rs/kivara`. Tag a release `v0.1.6`; the workflow publishes the five
CLI archives, nine Python wheels and `SHA256SUMS.txt`.

For an OG image, render `assets/hero-banner.svg` to PNG at 1200×630 with
`rsvg-convert`, Inkscape or a headless browser, and add to the landing page:

```html
<meta property="og:image" content="https://<host>/og-image.png" />
```

---

## 3. Pre-launch checklist

```sh
# Code gates (all must be green, zero warnings)
cargo test --workspace
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check
cargo check -p kivara-wasm --target wasm32-unknown-unknown

# Installer syntax
bash -n install.sh
# PowerShell: parser check in install.ps1 validation notes

# Demo reproducibility
python demo/generate_demo.py --run
powershell -ExecutionPolicy Bypass -File demo/record_demo.ps1

# Clean generated artifacts before tagging
python demo/generate_demo.py --clean
```

- [x] Pin every install command to `kivara-rs/kivara`.
- [ ] Tag `v0.1.6`; confirm the release contains 5 CLI archives, 9 Python
      wheels and `SHA256SUMS.txt`.
- [ ] Verify one installer end-to-end on a clean machine/container.
- [ ] Render the OG image; preview `website/index.html` locally.
- [ ] Confirm README links resolve (`assets/`, `docs/`, `SECURITY.md`, `CONTRIBUTING.md`).
- [ ] Confirm `kivara brand` prints the correct primary/legacy extensions.
- [ ] Re-run `kivara bench --chunks 2000 --queries 300 --seed 42 --quantize` on
      the release binary and update `assets/benchmarks.svg` / README if the
      numbers moved materially.
- [ ] Check `git status` is clean of `.kiv`, `.sealed`, `demo-*` and `target/`.

---

## 4. Demo script (5 minutes, fully offline)

Run `python demo/generate_demo.py --run`, or step through manually:

| Time | Action | Line to say |
|---|---|---|
| 0:00 | `kivara init demo.kiv --quantize int8` | "One command, one file. No server, no config." |
| 0:20 | `kivara add demo.kiv demo-corpus --recursive --embedder hashing` | "Six documents, including an Amharic one and a page break, all indexed into the same file." |
| 0:50 | `kivara stats demo.kiv` | "21 chunks, 21 vectors, 21 entities, schema v8, 319 KB." |
| 1:10 | `kivara query demo.kiv "How does the retry budget work?" --top-k 5 --no-rerank` | "Hybrid BM25 plus HNSW, fused with RRF. Every hit has an exact citation and a trust marker." |
| 1:45 | `kivara query demo.kiv "privacy" --no-vector --top-k 3 --no-rerank` | "Note the p. 2 citation. The source has a form feed, and Kivara kept the page number." |
| 2:10 | `kivara query demo.kiv "የአማርኛ ፍለጋ" --no-vector --top-k 3 --no-rerank` | "Ethiopic FTS5 works out of the box." |
| 2:35 | `keygen` → `sign` → `verify` | "The manifest is Ed25519-signed over a BLAKE3 digest of every chunk. Edit one chunk and verification fails." |
| 3:20 | `seal` → `unseal` | "Argon2id plus ChaCha20-Poly1305. Wrong password is rejected by authentication." |
| 4:00 | `kivara serve demo.kiv --port 8080 --token demo-token` + `curl /v1/query` | "Any client, whether Flutter, Go, Java or a browser, gets the same engine over a token-authenticated REST API." |
| 4:30 | `kivara chat demo.kiv` / `kivara ui demo.kiv --open` | "Or just talk to it, or open the Studio." |

Recording: `demo/record_demo.ps1` writes `demo/demo.cast` (asciinema v2) and
`demo/transcript.txt`. Install [`agg`](https://github.com/asciinema/agg) to
render `demo/demo.gif`, then attach it to the release notes and README.

---

## 5. Release notes (draft)

**Kivara v0.1.6: the entire RAG stack in one file**

Kivara is a zero-config, embedded RAG engine in pure safe Rust. One portable
`.kiv` SQLite bundle holds your text, FTS5 index, HNSW vector graph, entity
graph, snapshots, policy and attestation.

Highlights:

- **Hybrid retrieval**: BM25, HNSW and a multi-hop entity graph, RRF-fused,
  with MMR diversity and exact page/line citations.
- **Developer ergonomics**: `kivara serve` (token-authenticated REST),
  `kivara chat` (interactive REPL with follow-ups), `kivara ui --open`, an MCP
  stdio server, prebuilt Python wheels and SHA-256-verified CLI installers for
  Linux, macOS and Windows.
- **Local security**: Argon2id + ChaCha20-Poly1305 sealed bundles, Ed25519
  attestation with chunk-level BLAKE3 digests, traveling `BundlePolicy`,
  prompt-injection sanitization and trust markers.
- **Portable and efficient**: eight embedding providers, `hf-mirror` support,
  `int8` (−74.2%) and 1-bit binary (−96.5%) quantization, a bounded-RAM paged
  vector cache and JSONL/CSV/ChromaDB import bridges.
- **Composable**: linked bundles without merging, time-travel queries,
  versioned retrieval recipes, energy-aware power modes and a pure-Rust LAN mesh.
- **Assurance**: `forbid(unsafe_code)`, no `unwrap` or `expect` in library code,
  424 tests, clean Clippy/fmt/WASM gates, an Anchor Matrix suite that checks
  feature composition under SQLite contention, and a concurrency stress suite
  covering WAL readers/writer, citation/HNSW sync and malformed files.
- **Measured tradeoffs**: `kivara bench --quantize` publishes Recall@10,
  MRR@10, p50/p99 and byte savings against exact f32 ground truth. int8 keeps
  0.9880 recall at −74.2% bytes; binary 1-bit keeps 0.0040 recall at −96.5%
  bytes on the sparse hashing corpus.

Dual-licensed MIT OR Apache-2.0.

---

## 6. Social posts

**X / Twitter (thread, 5 posts)**

1. > We shipped Kivara v0.1.6: the entire RAG stack in one portable `.kiv` file.
   > BM25 + HNSW + knowledge graph + governance, in pure safe Rust. No server,
   > no config, no cloud required. 🧵

2. > One file really means one file: text, FTS5 index, HNSW graph, entities,
   > snapshots, Ed25519 manifest and policy all live in a single SQLite bundle.
   > Copy it. Sync it. Version it. Ship it.

3. > Retrieval is genuinely hybrid: FTS5 BM25 + hand-written pure-Rust HNSW,
   > RRF-fused, graph-boosted, MMR-reranked. Every hit carries an exact
   > `doc > section (p.2, L17-25)` citation and a trust marker.

4. > Ships with `kivara serve` (token-authenticated REST), `kivara chat` (REPL),
   > Studio UI, MCP stdio, Python, Node.js and WASM. Plus ChaCha20-Poly1305
   > sealed bundles and Ed25519 tamper detection.

5. > `forbid(unsafe_code)`, 424 tests, clean Clippy/fmt/WASM gates, one-line
   > SHA-256-verified installers. MIT/Apache-2.0. Link below 👇

**LinkedIn / longer form**

> Today we're releasing Kivara v0.1.6, an embedded RAG engine that fits in one
> file.
>
> The problem we kept hitting: a RAG feature needs a vector DB, a keyword
> index, a graph store and a policy layer. Four systems to deploy, configure,
> back up and keep in sync. Kivara collapses them into a single SQLite `.kiv`
> bundle with additive schema migrations from v1 to v8.
>
> What's inside: hybrid BM25 + HNSW retrieval fused with RRF, multi-hop entity
> graph traversal, MMR diversity, exact page/line citations, 8 embedding
> providers with offline-first ONNX, int8 and 1-bit binary quantization,
> snapshots with time-travel queries, Argon2id + ChaCha20-Poly1305 encryption,
> Ed25519 attestation, traveling bundle policies, a token-authenticated REST
> API, an interactive chat REPL, MCP stdio, Python/Node/WASM bindings and a
> pure-Rust LAN mesh.
>
> It's written in Rust with `#![forbid(unsafe_code)]`, zero panicking unwraps in
> library code, and 424 passing tests. Measured on a 2,004-chunk corpus:
> 912 µs HNSW p50, 19,055 chunks/s ingestion, 5.70 ms hybrid p99. Quantization
> is measured too: int8 0.9880 Recall@10 at −74.2% bytes, binary 1-bit 0.0040
> at −96.5% bytes. All numbers are reproducible with `kivara bench`.
>
> One-line installers verify SHA-256 checksums before touching your PATH.
> MIT OR Apache-2.0. We'd love your feedback and contributions.

**Hacker News (Show HN)**

> Show HN: Kivara – the entire RAG stack in one portable .kiv file
>
> Hi HN, we built Kivara because we were tired of running four services to get
> one retrieval feature. It's a single SQLite file containing FTS5 BM25, a
> pure-safe-Rust HNSW index, an entity graph, snapshots, a signed manifest and
> a traveling policy.
>
> Some implementation notes that might be interesting: HNSW is hand-written
> (no unsafe), vector blobs support f32/int8/1-bit binary with Hamming
> scoring, fusion is RRF (k=60) with an optional MMR pass, and the Ed25519
> manifest signs a BLAKE3 digest over every chunk's content so post-hoc edits
> are detected. The REST server uses tiny_http with a per-client token bucket
> and bounded bodies. Engine crates forbid unsafe code and avoid unwrap/expect.
>
> Happy to answer questions about the quantization trade-offs or the schema
> migration strategy.

**Short blurb (README badge / package managers)**

> Ultra-fast, single-file embedded RAG engine in pure safe Rust. Hybrid BM25 +
> HNSW and a knowledge graph with exact citations, encryption and Ed25519
> signing. Zero config, offline-first.

---

## 7. Objection handling / FAQ

| Question | Answer |
|---|---|
| "Isn't this just SQLite + FTS5?" | FTS5 supplies lexical search. Kivara adds a hand-written HNSW graph, RRF fusion, multi-hop entity traversal, MMR, quantization, snapshots, signed manifests, policies, a vault and five client surfaces. |
| "Why not usearch / hnswlib / Qdrant?" | Those are excellent. Kivara optimizes for a different point: one portable file, zero deployment, `forbid(unsafe_code)`, and governance that travels with the data. Federation links bundles read-only; it is not a distributed cluster. |
| "Does 1-bit quantization hurt recall?" | Yes, and we publish the number. On the fixed-seed benchmark corpus, `int8` keeps **0.9880 Recall@10 / 1.0000 MRR@10** at −74.2% bytes, while `binary 1-bit` keeps only **0.0040 / 0.0133** at −96.5% bytes. Sign packing needs dense learned embeddings; on sparse hashing vectors it is near-random. `int8` is the low-risk default; `f32` is the baseline. |
| "Does Kivara run local CLIP or Whisper?" | Not in v0.1.x. Media assets are compressed blobs with header probes, synthetic hash-pattern thumbnails and caption/hashing retrieval. Neural vision/audio encoders are planned for v0.2.0. |
| "Do I need an API key?" | No. `onnx` runs locally, `hashing` is deterministic and fully offline, and `ask`/`/v1/ask` fall back to an offline extractive answer when no LLM is reachable. Remote providers are opt-in. |
| "Is it really memory-safe?" | Engine crates carry `#![forbid(unsafe_code)]` and avoid `unwrap`/`expect` in non-test code. `kivara-node` allows unsafe only because the `napi` macro expands to N-API calls. |
| "Can I migrate my existing data?" | `kivara import` handles JSONL, CSV and ChromaDB export directories (pure `rusqlite`, no Python). Legacy `.kivra` bundles open transparently and `kivara migrate` renames them. |
| "How do I know the numbers are real?" | Every figure in `assets/benchmarks.svg` comes from `kivara bench` with a fixed seed and a deterministic hashing embedder; the hardware, corpus size and query count are stated alongside. |

---

## 8. Distribution checklist

- [ ] GitHub Release `v0.1.6` with notes (§5), 5 archives + `SHA256SUMS.txt`.
- [ ] Landing page deployed (`website/index.html` is static, so any host works).
- [ ] README updated with the real repo URL and OG image.
- [ ] `crates.io`: publish `kivara-core`, `kivara-embed`, `kivara-cli`.
- [ ] PyPI: `maturin publish` from `crates/kivara-py`.
- [ ] npm: publish `crates/kivara-node`.
- [ ] Show HN, r/rust, Rust Users Forum, Rust Weekly / This Week in Rust.
- [ ] Short demo GIF attached to the release and README.
- [ ] `CONTRIBUTING.md` and `SECURITY.md` linked from the landing page.

---

## 9. Success metrics (first 30 days)

| Signal | Target |
|---|---|
| GitHub stars | organic, track daily |
| Installer downloads (release asset counts) | track per-platform split |
| `cargo install` / crates.io downloads | track per crate |
| Issues that are real bug reports vs. questions | triage within 48 h |
| Demo cast / GIF views | qualitative |
| Contribution PRs | first external PR is the milestone |

Do not buy stars, do not astroturf, and do not publish benchmark comparisons
against named competitors without a shared, reproducible harness.
