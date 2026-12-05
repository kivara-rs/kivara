# Contributing to Kivara

Thanks for your interest in improving Kivara! This document gets you from
clone to green CI in under five minutes and points you at the code.

## Development setup

```sh
git clone <your-fork>
cd kivara
cargo test --workspace          # everything must pass
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check
cargo check -p kivara-py         # bindings stay compilable
cargo check -p kivara-node
```

Optional (offline ONNX embeddings for manual testing):

```sh
pip install onnxruntime         # provides onnxruntime.dll / .so
set ORT_DYLIB_PATH=<...>/onnxruntime.dll
set KIVARA_MODEL_DIR=/path/to/bge-small-model
```

## Non-negotiable standards

1. **`#![forbid(unsafe_code)]`** in every engine crate (`kivara-core`,
   `kivara-embed`). The only exceptions are the FFI boundary crates
   (`kivara-py`, `kivara-node`) where the binding macro expansion requires it.
2. **Zero `.unwrap()` / `.expect()`** in `kivara-core` and `kivara-embed` —
   including test code (use the local `expect_ok` helpers). Use `thiserror`
   for every error surface.
3. **Every feature ships with tests.** `cargo test` and
   `cargo clippy --all-targets -- -D warnings` must be clean before you open
   a PR.
4. **Backward-compatible schema migrations.** Schema changes bump
   `SCHEMA_VERSION` and migrate older files additively — never require a
   re-index.

## Architecture map (where to start)

| Area | File | `good first issue` ideas |
|---|---|---|
| Chunker (markdown/code/text) | `crates/kivara-core/src/chunker.rs` | new language boundary rules, setext headings, table-aware chunking |
| Loaders (PDF/HTML/code) | `crates/kivara-core/src/loader.rs` | DOCX/ePub extractors, encoding detection |
| Storage & transactions | `crates/kivara-core/src/storage.rs` | per-collection FTS weights, snapshot APIs |
| HNSW vector index | `crates/kivara-core/src/vector_index.rs` | M-link pruning heuristics, deletions/tombstones |
| Quantization | `crates/kivara-core/src/quantize.rs` | per-dimension calibration, binary quantization |
| Metadata filtering | `crates/kivara-core/src/filter.rs` | range-set algebra, date scalars |
| Search (RRF/MMR) | `crates/kivara-core/src/search.rs` | weighted RRF, cross-lane dedup tuning |
| MCP server | `crates/kivara-cli/src/mcp.rs` | prompts capability, resource subscriptions |
| Studio UI | `crates/kivara-cli/src/ui.html` | keyboard nav, saved queries |
| Python bindings | `crates/kivara-py/src/lib.rs` | async methods, iterator APIs |
| Node bindings | `crates/kivara-node/src/lib.rs` | streaming query results |

Good first issues are typically: a new chunker language, a new loader
format, an extra MCP tool, a Studio UI improvement, or additional property
tests in `crates/kivara-core/tests/chaos.rs`.

## Pull requests

- One logical change per PR; keep refactors separate from features.
- Add or update tests for every behavior change.
- Update `README.md` when user-facing surface changes.
- CI runs the full matrix (Linux, Windows, macOS) — it must be green.

## Reporting security issues

See [SECURITY.md](SECURITY.md) for the model and please report suspected
vulnerabilities privately.

## License

By contributing you agree your contributions are dual-licensed under
MIT OR Apache-2.0.
