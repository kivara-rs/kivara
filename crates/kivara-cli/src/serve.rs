//! `kivara serve` — a small, token-authenticated REST API over one `.kiv`.
//!
//! The surface is intentionally OpenAI/Qdrant-friendly: every response is
//! JSON, every `/v1/*` call (except the health probe) requires a bearer
//! token, CORS preflight works out of the box, and the whole thing runs in
//! three lines from Flutter, Go, Java, Node or a browser.
//!
//! Routes:
//! - `GET  /v1/health` — liveness probe (public).
//! - `GET  /v1/stats` — aggregate index statistics.
//! - `POST /v1/ingest` — inline text or a file/directory path.
//! - `POST /v1/query` — hybrid retrieval with exact citations.
//! - `POST /v1/ask` — grounded answer (extractive by default, optional
//!   OpenAI-compatible chat endpoint).

use std::io::Read;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use kivara_core::Chunker;
use kivara_core::pipeline::{self, BatchEmbedder};
use kivara_core::search::{SearchFilter, SearchHit};
use kivara_core::storage::Storage;
use kivara_embed::EmbeddingProvider;
use serde_json::{Value, json};
use tiny_http::{Header, Request, Response, Server};

use crate::ui_server::RateLimiter;

/// Maximum accepted POST body (1 MiB) — bounded so a remote client cannot
/// exhaust memory by streaming an unbounded ingest request.
const MAX_BODY_BYTES: usize = 1024 * 1024;
const JSON: &str = "application/json; charset=utf-8";

/// Runtime configuration shared by the HTTP loop and the pure router.
pub(crate) struct ServeConfig {
    /// Bearer token required on `/v1/*` (health excluded).
    pub token: String,
    /// Embedding model identifier reported back to clients.
    pub model: String,
}

/// Generates an unpredictable per-process token (hex BLAKE3 digest).
fn generate_token() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let entropy = format!("kivara-serve:{nanos}:{}", std::process::id());
    let hash = kivara_core::content_hash(&entropy);
    hash[..32].to_string()
}

/// Starts the REST server on `bind:port` until the process is interrupted.
pub(crate) fn run(
    path: PathBuf,
    port: u16,
    bind: String,
    token: Option<String>,
    password: Option<&str>,
) -> Result<()> {
    let token = token
        .filter(|value| !value.trim().is_empty())
        .or_else(|| {
            std::env::var("KIVARA_SERVE_TOKEN")
                .ok()
                .filter(|value| !value.is_empty())
        })
        .unwrap_or_else(generate_token);
    crate::phase9_cmd::with_bundle_arc(&path, password, false, |storage| {
        let (embedder, backend) = crate::select_embedder(None)?;
        let cfg = ServeConfig {
            token: token.clone(),
            model: embedder.model_name().to_string(),
        };
        let server = Server::http((bind.as_str(), port))
            .map_err(|error| anyhow::anyhow!("binding {bind}:{port}: {error}"))?;
        println!("Kivara REST API → http://{bind}:{port}/v1/health  ({backend})");
        println!(
            "Authorization: Bearer {token}   (or --token / KIVARA_SERVE_TOKEN; /v1/health is public)"
        );
        println!("Ctrl+C to stop.");
        serve_requests(&server, storage.as_ref(), embedder.as_ref(), &cfg, None)
    })
}

/// Serves requests. `max_requests` bounds the loop for deterministic tests;
/// production passes `None` and serves until the socket closes.
fn serve_requests(
    server: &Server,
    storage: &Storage,
    embedder: &dyn EmbeddingProvider,
    cfg: &ServeConfig,
    max_requests: Option<usize>,
) -> Result<()> {
    let limiter = RateLimiter::new(120.0, 60.0, 8);
    for (index, request) in server.incoming_requests().enumerate() {
        if let Err(error) = handle(request, storage, embedder, cfg, &limiter) {
            eprintln!("[serve] request failed: {error:#}");
        }
        if max_requests.is_some_and(|max| index + 1 >= max) {
            return Ok(());
        }
    }
    Ok(())
}

/// Extracts the bearer token from `Authorization: Bearer …`,
/// `X-Kivara-Token: …`, or the `?token=` query parameter.
fn supplied_token(
    headers: &[Header],
    query: &std::collections::HashMap<String, String>,
) -> Option<String> {
    for header in headers {
        if header.field.equiv("authorization") {
            let value = header.value.as_str();
            return Some(value.strip_prefix("Bearer ").unwrap_or(value).to_string());
        }
        if header.field.equiv("x-kivara-token") {
            return Some(header.value.as_str().to_string());
        }
    }
    query.get("token").cloned()
}

fn optional_header(name: &str, value: &str) -> Option<Header> {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).ok()
}

fn add_cors<R: std::io::Read>(mut response: Response<R>) -> Response<R> {
    for (name, value) in [
        ("Access-Control-Allow-Origin", "*"),
        (
            "Access-Control-Allow-Headers",
            "Authorization, Content-Type, X-Kivara-Token",
        ),
        ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
    ] {
        if let Some(header) = optional_header(name, value) {
            response = response.with_header(header);
        }
    }
    response
}

fn handle(
    mut request: Request,
    storage: &Storage,
    embedder: &dyn EmbeddingProvider,
    cfg: &ServeConfig,
    limiter: &RateLimiter,
) -> Result<()> {
    let url = request.url().to_string();
    let (path, query_string) = match url.split_once('?') {
        Some((path, query)) => (path, query),
        None => (url.as_str(), ""),
    };
    let method = request.method().as_str().to_string();
    let query = parse_query(query_string);

    // CORS preflight never needs a token or a body.
    if method == "OPTIONS" {
        let response = add_cors(Response::empty(204));
        request.respond(response)?;
        return Ok(());
    }

    let token = supplied_token(request.headers(), &query);
    let client = request
        .remote_addr()
        .map_or_else(|| "unknown".to_string(), |address| address.ip().to_string());
    let _guard = match limiter.acquire(&client) {
        Ok(guard) => Some(guard),
        Err(status) => {
            let body = json!({ "error": "too many requests" }).to_string();
            return respond(request, status, JSON, body);
        }
    };

    let mut body = String::new();
    if method == "POST" {
        // The reader borrows `request`; keep it in its own scope so the
        // response can consume the request afterwards.
        let oversized = {
            let mut limited = request.as_reader().take(MAX_BODY_BYTES as u64 + 1);
            match limited.read_to_string(&mut body) {
                Ok(_) => body.len() > MAX_BODY_BYTES,
                Err(error) => {
                    let payload = json!({ "error": format!("{error}") }).to_string();
                    return respond(request, 400, JSON, payload);
                }
            }
        };
        if oversized {
            let payload = json!({ "error": "request body too large" }).to_string();
            return respond(request, 413, JSON, payload);
        }
    }

    let (status, content_type, payload) = route(
        storage,
        embedder,
        cfg,
        &method,
        path,
        &body,
        token.as_deref(),
    );
    respond(request, status, content_type, payload)
}

fn respond(request: Request, status: u16, content_type: &str, body: String) -> Result<()> {
    let mut response = Response::from_string(body).with_status_code(status);
    if let Some(header) = optional_header("Content-Type", content_type) {
        response = response.with_header(header);
    }
    request.respond(add_cors(response))?;
    Ok(())
}

/// Transport-free routing core — directly unit-testable without a socket.
fn route(
    storage: &Storage,
    embedder: &dyn EmbeddingProvider,
    cfg: &ServeConfig,
    method: &str,
    path: &str,
    body: &str,
    token: Option<&str>,
) -> (u16, &'static str, String) {
    if path == "/v1/health" && method == "GET" {
        let stats = storage.stats().ok();
        return json_response(
            200,
            json!({
                "status": "ok",
                "brand": kivara_core::paths::BRAND,
                "version": env!("CARGO_PKG_VERSION"),
                "schema_version": stats.as_ref().map_or(0, |value| value.schema_version),
                "model": cfg.model,
            }),
        );
    }
    if !path.starts_with("/v1/") {
        return json_response(
            404,
            json!({ "error": "not found", "hint": "try /v1/health" }),
        );
    }
    if token != Some(cfg.token.as_str()) {
        return json_response(
            401,
            json!({ "error": "unauthorized", "hint": "Authorization: Bearer <token>" }),
        );
    }

    let outcome = match (method, path) {
        ("GET", "/v1/stats") => stats_response(storage),
        ("POST", "/v1/ingest") => ingest_response(storage, embedder, body),
        ("POST", "/v1/query") => query_response(storage, embedder, body),
        ("POST", "/v1/ask") => ask_response(storage, embedder, body),
        ("GET", _) | ("POST", _) => Ok(json_response(
            404,
            json!({ "error": "unknown endpoint", "path": path }),
        )),
        _ => Ok(json_response(
            405,
            json!({ "error": "method not allowed", "allow": "GET, POST" }),
        )),
    };
    match outcome {
        Ok(parts) => parts,
        Err(error) => json_response(500, json!({ "error": format!("{error:#}") })),
    }
}

fn json_response(status: u16, value: Value) -> (u16, &'static str, String) {
    (status, JSON, value.to_string())
}

fn stats_response(storage: &Storage) -> Result<(u16, &'static str, String)> {
    let stats = storage.stats()?;
    Ok(json_response(
        200,
        json!({
            "documents": stats.documents,
            "chunks": stats.chunks,
            "embeddings": stats.embeddings,
            "entities": stats.entities,
            "total_chars": stats.total_chars,
            "file_bytes": stats.file_bytes,
            "schema_version": stats.schema_version,
        }),
    ))
}

/// Bridges `EmbeddingProvider` to the pipeline's `BatchEmbedder`.
struct RestEmbedder<'a>(&'a dyn EmbeddingProvider);

impl BatchEmbedder for RestEmbedder<'_> {
    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    fn embed_batch(&self, inputs: &[&str]) -> kivara_core::Result<Vec<Vec<f32>>> {
        self.0
            .embed(inputs)
            .map_err(|error| kivara_core::KivaraError::External(format!("{error}")))
    }
}

fn ingest_response(
    storage: &Storage,
    embedder: &dyn EmbeddingProvider,
    body: &str,
) -> Result<(u16, &'static str, String)> {
    let request: Value = serde_json::from_str(body).context("body must be a JSON object")?;
    let collection = request
        .get("collection")
        .and_then(Value::as_str)
        .unwrap_or("default")
        .to_string();
    let adapter = RestEmbedder(embedder);
    let (indexed, deduplicated, failed, new_chunks) =
        if let Some(path) = request.get("path").and_then(Value::as_str) {
            let recursive = request
                .get("recursive")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let before = storage.stats()?.chunks;
            let summary = pipeline::ingest_inputs(
                storage,
                &adapter,
                &[PathBuf::from(path)],
                recursive,
                |_| {},
                Some(collection.as_str()),
            )?;
            (
                summary.indexed,
                summary.deduplicated,
                summary.failed,
                storage.stats()?.chunks.saturating_sub(before).max(0) as usize,
            )
        } else if let Some(text) = request.get("text").and_then(Value::as_str) {
            if text.trim().is_empty() {
                bail!("`text` must not be empty");
            }
            let name = request
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("rest/ingest.md")
                .to_string();
            let chunker = kivara_core::AutoChunker::new(kivara_core::ChunkerConfig::default());
            let chunks = chunker.chunk(text)?;
            let before = storage.stats()?.chunks;
            let outcome = storage.add_document_in_collection(
                &name,
                &collection,
                kivara_core::DocKind::Markdown,
                text,
                &chunks,
            )?;
            pipeline::embed_missing(storage, &adapter, 32)?;
            let indexed = usize::from(!outcome.deduplicated);
            (
                indexed,
                usize::from(outcome.deduplicated),
                0,
                storage.stats()?.chunks.saturating_sub(before).max(0) as usize,
            )
        } else {
            bail!("provide either `text` or `path`");
        };
    Ok(json_response(
        200,
        json!({
            "object": "ingest_result",
            "indexed": indexed,
            "deduplicated": deduplicated,
            "failed": failed,
            "new_chunks": new_chunks,
            "collection": collection,
            "model": embedder.model_name(),
        }),
    ))
}

fn parse_query(query: &str) -> std::collections::HashMap<String, String> {
    let mut out = std::collections::HashMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        out.insert(key.to_string(), percent_decode(value));
    }
    out
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' && index + 2 < bytes.len() {
            let hex = &input[index + 1..index + 3];
            if let Ok(byte) = u8::from_str_radix(hex, 16) {
                out.push(byte);
                index += 3;
                continue;
            }
        }
        out.push(if bytes[index] == b'+' {
            b' '
        } else {
            bytes[index]
        });
        index += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn retrieve(
    storage: &Storage,
    embedder: &dyn EmbeddingProvider,
    request: &Value,
    default_top_k: usize,
) -> Result<(Vec<SearchHit>, String, usize)> {
    let query = request
        .get("query")
        .or_else(|| request.get("question"))
        .and_then(Value::as_str)
        .context("`query` (or `question`) must be a string")?
        .to_string();
    if query.trim().is_empty() {
        bail!("`query` must not be empty");
    }
    let top_k = request
        .get("top_k")
        .and_then(Value::as_u64)
        .map_or(default_top_k, |value| (value as usize).clamp(1, 100));
    let no_vector = request
        .get("no_vector")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let vector = if no_vector {
        None
    } else {
        let mut vectors = embedder.embed(&[query.as_str()]).context("embed query")?;
        vectors.pop()
    };
    let filter = SearchFilter {
        document_path: request
            .get("document")
            .and_then(Value::as_str)
            .map(str::to_string),
        collection: request
            .get("collection")
            .and_then(Value::as_str)
            .map(str::to_string),
        metadata: None,
        embedding_model: Some(embedder.model_name().to_string()),
        metric: None,
    };
    let fetch_k = top_k.saturating_mul(4).max(top_k + 4);
    let mut hits = match request.get("mmr_lambda").and_then(Value::as_f64) {
        Some(lambda) => storage.search_hybrid_with_mmr(
            &query,
            vector.as_deref(),
            fetch_k,
            Some(&filter),
            true,
            lambda as f32,
        )?,
        None => storage.search_hybrid_with_boost(
            &query,
            vector.as_deref(),
            fetch_k,
            Some(&filter),
            true,
        )?,
    };
    hits.truncate(top_k);
    Ok((hits, query, top_k))
}

fn hits_json(storage: &Storage, hits: &[SearchHit]) -> Value {
    Value::Array(
        hits.iter()
            .enumerate()
            .map(|(index, hit)| {
                let security = storage.chunk_security(hit.chunk_id).ok().flatten();
                let trust = security.as_ref().map_or_else(
                    || kivara_core::TrustLevel::TrustedLocal,
                    |entry| entry.trust_level,
                );
                let provenance = security
                    .as_ref()
                    .map_or_else(String::new, |entry| entry.provenance.clone());
                json!({
                    "id": hit.chunk_id,
                    "score": hit.score,
                    "source": hit.source.as_str(),
                    "document": hit.document_path,
                    "collection": hit.collection,
                    "hierarchy": hit.hierarchy_path,
                    "seq": hit.seq,
                    "page_number": hit.page_number,
                    "line_start": hit.line_start,
                    "line_end": hit.line_end,
                    "citation": kivara_core::format_citation(index + 1, hit),
                    "trust_level": trust.as_str(),
                    "trust_marker": kivara_core::provenance_marker(trust, &provenance),
                    "content": hit.content,
                    "payload": hit.metadata,
                })
            })
            .collect(),
    )
}

fn query_response(
    storage: &Storage,
    embedder: &dyn EmbeddingProvider,
    body: &str,
) -> Result<(u16, &'static str, String)> {
    let request: Value = serde_json::from_str(body).context("body must be a JSON object")?;
    let (hits, query, top_k) = retrieve(storage, embedder, &request, 8)?;
    let data = hits_json(storage, &hits);
    Ok(json_response(
        200,
        json!({
            "object": "list",
            "data": data,
            // Friendly alias for Qdrant-style clients.
            "results": data,
            "count": hits.len(),
            "top_k": top_k,
            "query": query,
            "model": embedder.model_name(),
        }),
    ))
}

fn ask_response(
    storage: &Storage,
    embedder: &dyn EmbeddingProvider,
    body: &str,
) -> Result<(u16, &'static str, String)> {
    let request: Value = serde_json::from_str(body).context("body must be a JSON object")?;
    let question = request
        .get("question")
        .or_else(|| request.get("query"))
        .and_then(Value::as_str)
        .context("`question` must be a string")?
        .to_string();
    let (hits, _, _) = retrieve(storage, embedder, &request, 6)?;
    let sources = hits_json(storage, &hits);
    if hits.is_empty() {
        return Ok(json_response(
            200,
            json!({
                "object": "answer",
                "mode": "empty",
                "answer": "No relevant context found in this bundle.",
                "sources": [],
                "question": question,
            }),
        ));
    }
    let prompt = crate::ask::build_secure_prompt(&question, &hits, storage)?;
    let endpoint = request
        .get("endpoint")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| std::env::var("KIVARA_CHAT_ENDPOINT").ok());
    let use_chat = !request
        .get("extractive")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if let Some(endpoint) = endpoint.filter(|_| use_chat) {
        let model = request
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("llama3.2");
        let api_key = std::env::var("OPENAI_API_KEY").ok();
        match crate::ask::call_chat(&endpoint, model, &prompt, api_key.as_deref()) {
            Ok(answer) => {
                return Ok(json_response(
                    200,
                    json!({
                        "object": "answer", "mode": "chat", "answer": answer,
                        "model": model, "question": question, "sources": sources,
                    }),
                ));
            }
            Err(error) => {
                // A missing local LLM is not an API failure: fall back to the
                // deterministic, fully offline extractive answer.
                eprintln!("[serve] chat endpoint unavailable ({error:#}); using extractive answer");
            }
        }
    }
    Ok(json_response(
        200,
        json!({
            "object": "answer",
            "mode": "extractive",
            "answer": extractive_answer(&question, &hits),
            "question": question,
            "sources": sources,
        }),
    ))
}

/// Deterministic offline answer: a compact synthesis of the top retrieved
/// chunks, each carrying its exact `[n] doc > section (page/line)` citation.
fn extractive_answer(question: &str, hits: &[SearchHit]) -> String {
    let mut out = format!("Question: {question}\n\nTop evidence from this bundle:\n");
    for (index, hit) in hits.iter().take(3).enumerate() {
        let flat = hit.content.split_whitespace().collect::<Vec<_>>().join(" ");
        let excerpt: String = flat.chars().take(240).collect();
        out.push_str(&format!(
            "\n{} {excerpt}",
            kivara_core::format_citation(index + 1, hit)
        ));
    }
    out.push_str(
        "\n\n(Offline extractive mode — set KIVARA_CHAT_ENDPOINT or pass `endpoint` for LLM synthesis.)",
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use kivara_embed::HashingEmbedder;
    use std::sync::Arc;

    fn expect_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("expected success, got: {error:?}"),
        }
    }

    fn fixture() -> (Storage, HashingEmbedder, ServeConfig) {
        let storage = expect_ok(Storage::open_in_memory());
        let embedder = expect_ok(HashingEmbedder::new(64));
        let cfg = ServeConfig {
            token: "test-token".to_string(),
            model: embedder.model_name().to_string(),
        };
        (storage, embedder, cfg)
    }

    fn call(
        storage: &Storage,
        embedder: &dyn EmbeddingProvider,
        cfg: &ServeConfig,
        method: &str,
        path: &str,
        body: &str,
        token: Option<&str>,
    ) -> (u16, String) {
        let (status, _, payload) = route(storage, embedder, cfg, method, path, body, token);
        (status, payload)
    }

    #[test]
    fn health_is_public_and_reports_brand() {
        let (storage, embedder, cfg) = fixture();
        let (status, body) = call(&storage, &embedder, &cfg, "GET", "/v1/health", "", None);
        assert_eq!(status, 200);
        let value: Value = expect_ok(serde_json::from_str(&body));
        assert_eq!(value["status"], "ok");
        assert_eq!(value["brand"], "Kivara");
    }

    #[test]
    fn protected_routes_require_the_bearer_token() {
        let (storage, embedder, cfg) = fixture();
        let (missing, _) = call(&storage, &embedder, &cfg, "GET", "/v1/stats", "", None);
        assert_eq!(missing, 401);
        let (wrong, _) = call(
            &storage,
            &embedder,
            &cfg,
            "GET",
            "/v1/stats",
            "",
            Some("nope"),
        );
        assert_eq!(wrong, 401);
        let (ok, body) = call(
            &storage,
            &embedder,
            &cfg,
            "GET",
            "/v1/stats",
            "",
            Some("test-token"),
        );
        assert_eq!(ok, 200);
        let value: Value = expect_ok(serde_json::from_str(&body));
        assert_eq!(value["schema_version"], 8);
    }

    #[test]
    fn ingest_then_query_returns_cited_hits() {
        let (storage, embedder, cfg) = fixture();
        let ingest =
            r#"{"text":"The retry budget is five attempts per request.","name":"guide.md"}"#;
        let (status, body) = call(
            &storage,
            &embedder,
            &cfg,
            "POST",
            "/v1/ingest",
            ingest,
            Some("test-token"),
        );
        assert_eq!(status, 200, "{body}");
        let value: Value = expect_ok(serde_json::from_str(&body));
        assert_eq!(value["indexed"], 1);

        let query = r#"{"query":"retry budget","top_k":5}"#;
        let (status, body) = call(
            &storage,
            &embedder,
            &cfg,
            "POST",
            "/v1/query",
            query,
            Some("test-token"),
        );
        assert_eq!(status, 200, "{body}");
        let value: Value = expect_ok(serde_json::from_str(&body));
        assert_eq!(value["object"], "list");
        assert!(value["count"].as_u64().unwrap_or(0) > 0);
        assert!(
            value["data"][0]["citation"]
                .as_str()
                .unwrap_or("")
                .contains("guide.md")
        );
    }

    #[test]
    fn ask_defaults_to_offline_extractive_answer() {
        let (storage, embedder, cfg) = fixture();
        let ingest = r#"{"text":"Sourdough starter needs daily feeding.","name":"cook.md"}"#;
        let _ = call(
            &storage,
            &embedder,
            &cfg,
            "POST",
            "/v1/ingest",
            ingest,
            Some("test-token"),
        );
        let ask = r#"{"question":"How often should I feed the starter?"}"#;
        let (status, body) = call(
            &storage,
            &embedder,
            &cfg,
            "POST",
            "/v1/ask",
            ask,
            Some("test-token"),
        );
        assert_eq!(status, 200, "{body}");
        let value: Value = expect_ok(serde_json::from_str(&body));
        assert_eq!(value["mode"], "extractive");
        assert!(value["answer"].as_str().unwrap_or("").contains("cook.md"));
        assert!(value["sources"].as_array().map(Vec::len).unwrap_or(0) > 0);
    }

    #[test]
    fn unknown_endpoint_and_bad_method_are_typed() {
        let (storage, embedder, cfg) = fixture();
        let (not_found, _) = call(
            &storage,
            &embedder,
            &cfg,
            "GET",
            "/v1/nope",
            "",
            Some("test-token"),
        );
        assert_eq!(not_found, 404);
        let (bad_method, _) = call(
            &storage,
            &embedder,
            &cfg,
            "DELETE",
            "/v1/stats",
            "",
            Some("test-token"),
        );
        assert_eq!(bad_method, 405);
        let (outside, _) = call(&storage, &embedder, &cfg, "GET", "/", "", None);
        assert_eq!(outside, 404);
    }

    #[test]
    fn percent_decode_handles_plus_and_hex() {
        assert_eq!(percent_decode("a+b%20c%2Fd"), "a b c/d");
        assert_eq!(percent_decode("plain"), "plain");
    }

    #[test]
    fn generated_token_is_hex_of_expected_length() {
        let first = generate_token();
        assert_eq!(first.len(), 32);
        assert!(first.chars().all(|ch| ch.is_ascii_hexdigit()));
    }

    #[test]
    fn real_http_roundtrip_health_stats_and_unauthorized() {
        use std::net::TcpListener;
        let listener = expect_ok(TcpListener::bind("127.0.0.1:0"));
        let port = expect_ok(listener.local_addr()).port();
        let server = expect_ok(Server::from_listener(listener, None));
        let (storage, embedder, cfg) = fixture();
        let storage = Arc::new(storage);
        let embedder: Arc<dyn EmbeddingProvider> = Arc::new(embedder);
        let handle = std::thread::spawn(move || {
            let _ = serve_requests(&server, storage.as_ref(), embedder.as_ref(), &cfg, Some(3));
        });

        let base = format!("http://127.0.0.1:{port}");
        let mut health = expect_ok(ureq::get(&format!("{base}/v1/health")).call());
        let health_text = expect_ok(health.body_mut().read_to_string());
        let health: Value = expect_ok(serde_json::from_str(&health_text));
        assert_eq!(health["status"], "ok");

        // ureq 3 surfaces non-2xx responses as `Err(StatusCode)` by default.
        let unauthorized = ureq::get(&format!("{base}/v1/stats")).call();
        assert!(unauthorized.is_err(), "stats must require the token");

        let mut stats = expect_ok(
            ureq::get(&format!("{base}/v1/stats"))
                .header("Authorization", "Bearer test-token")
                .call(),
        );
        let stats_text = expect_ok(stats.body_mut().read_to_string());
        let stats: Value = expect_ok(serde_json::from_str(&stats_text));
        assert_eq!(stats["schema_version"], 8);
        handle.join().expect("server thread");
    }
}
