# Project: Kivara — Ultra-Fast, Single-File Embedded RAG Engine in Rust

## Vision
Build `Kivara` (`.kiv` file format), a zero-config, production-grade, embedded Retrieval-Augmented Generation (RAG) engine in Rust. It must outperform existing solutions in speed, memory safety, and retrieval accuracy.

## Core Architecture (Workspace Crates)
1. `crates/kivara-core`:
   - **Single-File Storage**: Custom transactional storage backed by `rusqlite` (with WAL mode & custom binary blob encoding for vectors) so all metadata, chunks, FTS5 full-text index, and HNSW vector graph live inside ONE portable `.kiv` file.
   - **Smart Semantic & Structure-Aware Chunker**: Splits Markdown, code (AST/indentation-aware), and plain text while preserving headers/context hierarchy.
   - **True Hybrid Search**: Combines `SQLite FTS5` (BM25 lexical search) + `usearch` or `instant-distance` (HNSW dense vector search) fused via **Reciprocal Rank Fusion (RRF)** and metadata filtering.
   - **Lightweight Knowledge Graph (Entity-Chunk Linking)**: Extracts key entities/terms and links related chunks for multi-hop retrieval.
2. `crates/kivara-embed`:
   - 100% local, offline-first embedding & cross-encoder reranking using `fastembed` (ONNX Runtime) with lazy model loading and batching.
3. `crates/kivara-cli`:
   - High-performance CLI built with `clap` (`kivara init`, `kivara add`, `kivara query`, `kivara stats`).
4. `crates/kivara-py` (Phase 2):
   - Python bindings via `pyo3` + `maturin`.

## Strict Engineering Standards
- **Zero `.unwrap()` or `.expect()`** in `kivara-core` and `kivara-embed`. Use `thiserror` for strongly-typed error enums.
- **Zero-Copy & Low Allocation**: Prefer `&str`, slices, and streaming iterators over unnecessary `.clone()` or `String` allocations.
- **Concurrency**: Thread-safe (`Send + Sync`) engine design using `parking_lot` or `tokio::sync`.
- **Verification**: Every module MUST include thorough unit and integration tests. Always run `cargo clippy --all-targets` and `cargo test` after every change.

## Environment Notes (this machine)
- Toolchain: `stable-x86_64-pc-windows-msvc` is the rustup default; MSVC Build Tools 2022 are installed.
- Smart App Control must stay **off** — while ON it blocks all freshly compiled Rust build scripts/proc-macros (os error 4551) and nothing can build.
- Network: crates.io, PyPI and Microsoft CDNs are reachable; **github.com is blocked** — avoid dependencies/fetches that require GitHub access.
- `rusqlite` 0.43: use `default-features = false, features = ["bundled"]` (the `fts5` feature no longer exists; bundled SQLite is compiled with `-DSQLITE_ENABLE_FTS5` unconditionally).
