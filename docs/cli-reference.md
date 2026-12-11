# CLI reference

Complete command surface for `kivara` v0.1.4. For installation, the 30-second quickstart and measured benchmarks, start with the [README](../README.md).

`kivara --help` groups commands into Core, Servers & Interactive, Snapshots & Evaluation, Security & Governance, Multilingual & Memory, and Import, Media & Diagnostics. Global flag: `--password` (or `KIVARA_PASSWORD`) opens sealed bundles.

## Command families

| Family | Commands |
|---|---|
| Core | `init` · `add` · `query` · `stats` · `delete` · `collections` · `doctor --repair` · `migrate` · `brand` |
| Servers & interactive | `serve` (REST) · `chat` (REPL) · `ui --open` (Studio) · `watch` (live indexing) · `mcp` (JSON-RPC stdio) |
| Answers & cost | `ask` (OpenAI-compatible chat) · `cost` (token/API estimate) |
| Retrieval tuning | `metric` · `eval-add` / `eval-list` / `eval-remove` / `eval` · `annotate` / `annotations` · `observability` · `cache-stats` · `export-html` |
| Snapshots | `snapshot` · `snapshots` · `diff` · `rollback` |
| Import | `import` (JSONL / CSV / ChromaDB) |
| Security & governance | `seal` · `unseal` · `sanitize` · `keygen` · `sign` · `verify` · `policy` |
| Recipes & mesh | `recipe --save` / `--list` / `--rollback` · `mesh serve` · `mesh fetch` |
| Media & memory | `media-add` · `media-list` · `media-search` · `media-info` · `remember` · `recall` · `prune` |
| Multilingual | `lang-detect` · `lang-pack` · `lang-stats` · `lang-inspect` · `lang-tune` |
| Benchmarks | `bench --chunks ... --queries ...` · `bench --scale 100000` · `bench --quantize[=int8\|binary]` |

`kivara init --interactive` runs a guided wizard for language focus, embedding provider and quantization.

## Query flags that matter

```sh
kivara query knowledge.kiv "topic" \
  --top-k 8 --collection tenant-a --mmr-lambda 0.35 \
  --link law.kiv --link notes.kiv \
  --as-of before-demo \
  --power-mode battery \
  --recipe my-recipe --agent analyst
```

- `--link` queries other bundles read-only; no data or config is merged.
- `--as-of` performs a read-only historical search against a named snapshot.
- `--power-mode` accepts `battery`, `balanced` or `performance`.
- `--no-vector`, `--no-rerank`, `--no-graph-boost` disable individual retrieval lanes.
- `--quantize int8` on `init`/`add` stores vectors in 264 B instead of 1,024 B per 256-dim vector with measured 0.9880 Recall@10.
- `--quantize binary` packs to 36 B with Hamming scoring; it is intended for dense learned embeddings. On sparse hashing vectors it measures 0.0040 Recall@10 (see the [README benchmarks](../README.md#measured-performance)).

Every hit carries an exact `[n] document > section (p. 2, lines 17-25)` citation and a trust marker.

## REST API

```sh
kivara serve knowledge.kiv --port 8080 --bind 127.0.0.1 --token secret
# KIVARA_SERVE_TOKEN also works; a random hex token is generated when omitted.
```

Built on `tiny_http` with a per-client token bucket, active-connection cap, bounded 1 MiB POST bodies and CORS preflight.

| Method | Path | Auth | Body |
|---|---|---|---|
| `GET` | `/v1/health` | public | — |
| `GET` | `/v1/stats` | bearer | — |
| `POST` | `/v1/ingest` | bearer | `{"text":"...","name":"doc.md","collection":"docs"}` or `{"path":"./docs","recursive":true}` |
| `POST` | `/v1/query` | bearer | `{"query":"...","top_k":5,"collection":"docs","mmr_lambda":0.35}` |
| `POST` | `/v1/ask` | bearer | `{"question":"...","endpoint":"http://localhost:11434/v1","model":"llama3.2"}` |

Auth accepts `Authorization: Bearer <token>` or `X-Kivara-Token`. Responses include both `data` and `results` aliases for Qdrant-style clients. Each hit contains `page_number`, `line_start`, `line_end`, a formatted `citation`, `trust_level` and `trust_marker`.

```sh
curl -s http://127.0.0.1:8080/v1/health

curl -s -X POST http://127.0.0.1:8080/v1/query \
  -H 'Authorization: Bearer secret' -H 'Content-Type: application/json' \
  -d '{"query":"How do retries work?","top_k":5}'
```

`/v1/ask` builds a prompt with trust markers and calls any OpenAI-compatible chat endpoint (`KIVARA_CHAT_ENDPOINT` or the request's `endpoint`). If no LLM is reachable it returns a deterministic offline extractive answer; pass `"extractive": true` to force that mode.

## Chat REPL

```sh
kivara chat knowledge.kiv --top-k 5 --embedder hashing
```

```
kivara› How do retries work?
  [1] docs/reliability.md > Reliability / Retry budget | p.1 L3-8
  [2] docs/api.md > Public API / Error codes | p.1 L12-20
kivara› /stats          # documents, chunks, vectors, entities, file size
kivara› /sources        # sources from the last answer
kivara› /lang am        # pin a language (bare /lang clears it)
kivara› /history        # conversation so far
kivara› /quit
```

Short anaphoric follow-ups ("why?", "and that?") inherit the previous question. Citations are exact `document > section | page/line` strings.

## Studio UI and MCP

- `kivara ui knowledge.kiv --open` serves a self-contained single-page explorer on `http://127.0.0.1:7878`: stats cards, side-by-side BM25 / Vector / Graph lanes, chunk inspector, interactive SVG entity graph, exact location citations, CSRF/DNS-rebinding protection and per-client rate limiting. No external JS or assets.
- `kivara mcp knowledge.kiv` speaks JSON-RPC 2.0 over stdio. Tools include `kivara_search`, `kivara_ingest`, `kivara_stats`, `kivara_media_add`, `kivara_language_stats` and `kivara_remember`; resources are `kivara://documents` and `kivara://entities`. Traveling `BundlePolicy` rules are enforced here too.

Example tool call:

```json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"kivara_search","arguments":{"query":"retries","top_k":5}}}
```

## Benchmarks, evaluation and annotations

```sh
kivara bench --chunks 2000 --queries 300 --seed 42 --quantize
kivara bench --scale 100000
kivara bench --quantize binary
```

`bench --quantize` reports Recall@10, MRR@10, p50/p99 scan latency and byte savings against exact f32 ground truth over the same corpus and scan path.

```sh
kivara eval-add --db knowledge.kiv "How do retries work?" --expected chunk:42 --language en
kivara eval-list knowledge.kiv
kivara eval knowledge.kiv
kivara annotate --db knowledge.kiv "How do retries work?" --verdict good --chunk-id 42
kivara annotations knowledge.kiv
kivara observability knowledge.kiv
kivara export-html knowledge.kiv --output report.html
```

Evaluation cases feed `lang-tune` grid search and the retrieval observability panel (hit rate, fallback rate, latency percentiles).

## Import and migration bridges

```sh
kivara import --db knowledge.kiv records.jsonl
kivara import --db knowledge.kiv export.csv --format csv \
  --text-column body --metadata-columns "year,author" --delimiter ","
kivara import --db knowledge.kiv ./chroma-export --format chroma
```

The ChromaDB reader is pure `rusqlite` — no Python required. JSONL accepts `{"text": ..., "metadata": ...}` per line. Every import is transactional. Legacy `.kivra` bundles open transparently; `kivara migrate` renames them to `.kiv` and keeps a backup.

## Collections, filters and languages

```sh
kivara add knowledge.kiv ./tenant-a --collection tenant-a
kivara query knowledge.kiv "revenue" --collection tenant-a
kivara collections knowledge.kiv
kivara delete "docs/old.md" --db knowledge.kiv --collection tenant-a
```

Rich `MetadataFilter` predicates (`and`, `eq`, `gt`, `in`, `contains`, …) apply to every retrieval lane. Amharic / Ethiopic FTS5 is supported, along with `.kiv-tune.json` portable language packages and `lang-tune` grid search over stored evaluation cases. See [Guides → Multilingual retrieval](guides.md#multilingual-retrieval).

## Reproducible demo

```sh
python demo/generate_demo.py --run
powershell -ExecutionPolicy Bypass -File demo/record_demo.ps1
python demo/generate_demo.py --clean
```

The generator uses only the Python standard library and produces an offline corpus plus command scripts. Messaging and the step-by-step demo script live in [`.github/launch-notes.md`](../.github/launch-notes.md).
