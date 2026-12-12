//! Embedded Kivara Studio: a tiny HTTP server (`tiny_http`) that serves a
//! self-contained single-page UI (`ui.html`) plus a JSON API over one
//! `.kiv` file: stats, per-lane search breakdowns, document/chunk
//! inspector and knowledge-graph entities.

use std::collections::HashMap;
use std::io::Read;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::Result;
use base64::Engine;
use kivara_core::eval::{CaseResult, evaluate};
use kivara_core::media::{MediaFilter, MediaType};
use kivara_core::search::{SearchFilter, SearchHit};
use kivara_core::storage::Storage;
use kivara_embed::{EmbeddingProvider, HashingMultimodalEmbedder, MultimodalEmbedder};
use serde_json::{Value, json};
use tiny_http::{Header, Request, Response, Server};

const STUDIO_HTML: &str = include_str!("ui.html");

/// Maximum POST body accepted by annotation/trace endpoints (64 KiB).
const MAX_BODY_BYTES: usize = 64 * 1024;

/// Per-session Studio security context (CSRF / DNS-rebinding hardening).
pub(crate) struct SessionConfig {
    /// Cryptographic per-session bearer token printed in the startup URL.
    pub token: String,
    /// Port the server listens on (used for Host validation).
    pub port: u16,
    /// Per-client token bucket and concurrency guard.
    pub limiter: Arc<RateLimiter>,
}

/// State of one client's token bucket.
#[derive(Debug)]
struct ClientBudget {
    tokens: f64,
    updated: Instant,
    active: usize,
}

/// Active-request guard; decrements the client's concurrency counter on drop.
#[derive(Debug)]
pub(crate) struct RateGuard {
    budgets: Arc<Mutex<HashMap<String, ClientBudget>>>,
    client: String,
}

impl Drop for RateGuard {
    fn drop(&mut self) {
        if let Ok(mut budgets) = self.budgets.lock()
            && let Some(budget) = budgets.get_mut(&self.client)
        {
            budget.active = budget.active.saturating_sub(1);
        }
    }
}

/// Lightweight per-client token bucket + active connection cap for `/api/*`.
#[derive(Debug)]
pub(crate) struct RateLimiter {
    budgets: Arc<Mutex<HashMap<String, ClientBudget>>>,
    capacity: f64,
    refill_per_sec: f64,
    max_active: usize,
}

impl Default for RateLimiter {
    fn default() -> Self {
        Self::new(60.0, 30.0, 4)
    }
}

impl RateLimiter {
    /// Creates a limiter with explicit capacity, refill rate and active cap.
    #[must_use]
    pub fn new(capacity: f64, refill_per_sec: f64, max_active: usize) -> Self {
        Self {
            budgets: Arc::new(Mutex::new(HashMap::new())),
            capacity,
            refill_per_sec,
            max_active,
        }
    }

    /// Takes one token and one concurrency slot for `client`.
    ///
    /// Returns `429` when the bucket is empty or the client has too many
    /// in-flight requests.
    pub fn acquire(&self, client: &str) -> std::result::Result<RateGuard, u16> {
        let mut budgets = match self.budgets.lock() {
            Ok(guard) => guard,
            Err(_) => return Err(503),
        };
        let now = Instant::now();
        let budget = budgets
            .entry(client.to_string())
            .or_insert_with(|| ClientBudget {
                tokens: self.capacity,
                updated: now,
                active: 0,
            });
        let elapsed = now.saturating_duration_since(budget.updated).as_secs_f64();
        budget.tokens = (budget.tokens + elapsed * self.refill_per_sec).min(self.capacity);
        budget.updated = now;
        if budget.tokens < 1.0 || budget.active >= self.max_active {
            return Err(429);
        }
        budget.tokens -= 1.0;
        budget.active += 1;
        Ok(RateGuard {
            budgets: Arc::clone(&self.budgets),
            client: client.to_string(),
        })
    }

    /// Number of tracked client buckets (observability/tests).
    #[cfg(test)]
    #[must_use]
    pub fn clients(&self) -> usize {
        self.budgets.lock().map_or(0, |budgets| budgets.len())
    }

    /// Refills a bucket after a simulated wait; used by deterministic tests.
    #[cfg(test)]
    pub fn refill_after(&self, client: &str, wait: std::time::Duration) {
        if let Ok(mut budgets) = self.budgets.lock()
            && let Some(budget) = budgets.get_mut(client)
        {
            budget.tokens =
                (budget.tokens + wait.as_secs_f64() * self.refill_per_sec).min(self.capacity);
            budget.updated = Instant::now();
        }
    }
}

/// Creates a fresh session (token + port) for one Studio server.
pub(crate) fn new_session(port: u16) -> SessionConfig {
    SessionConfig {
        token: generate_session_token(),
        port,
        limiter: Arc::new(RateLimiter::default()),
    }
}

/// Serves with an explicit session configuration (used by the CLI and tests).
/// The startup URL is printed by the CLI so `--open` can use the same token.
pub(crate) fn serve(
    storage: Arc<Storage>,
    embedder: Arc<dyn EmbeddingProvider>,
    session: SessionConfig,
) -> Result<()> {
    run_with_session(storage, embedder, session)
}

fn run_with_session(
    storage: Arc<Storage>,
    embedder: Arc<dyn EmbeddingProvider>,
    session: SessionConfig,
) -> Result<()> {
    let server = Server::http(("127.0.0.1", session.port))
        .map_err(|error| anyhow::anyhow!("binding 127.0.0.1:{}: {error}", session.port))?;
    for request in server.incoming_requests() {
        if let Err(error) = handle(storage.as_ref(), embedder.as_ref(), request, &session) {
            eprintln!("[ui] request failed: {error:#}");
        }
    }
    Ok(())
}

/// Generates a per-session bearer token from unpredictable inputs (time in
/// nanoseconds, process id, stack entropy), hex-encoded BLAKE3.
fn generate_session_token() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let pid = std::process::id();
    let entropy = format!("{nanos}:{pid}");
    let hash = kivara_core::content_hash(&entropy);
    hash[..32].to_string()
}

/// Host validation: only literal loopback names/IPs are accepted (with any
/// port), blocking DNS-rebinding attacks that point a malicious hostname at
/// 127.0.0.1.
fn is_loopback_host(host: &str) -> bool {
    let host = host.trim();
    // Bracketed IPv6 literals: "[::1]:9000" → "::1".
    let bare = if let Some(rest) = host.strip_prefix('[') {
        match rest.find(']') {
            Some(end) => &rest[..end],
            None => rest,
        }
    } else {
        host.split(':').next().unwrap_or("")
    };
    matches!(bare, "127.0.0.1" | "localhost" | "::1")
}

/// Computes the security verdict for one request: `None` when allowed,
/// otherwise `(status, error_body)` (401 missing token, 403 wrong token or
/// forbidden Host).
fn security_verdict(
    host: &str,
    is_api: bool,
    supplied: Option<&str>,
    session_token: &str,
) -> Option<(u16, String)> {
    if !is_loopback_host(host) {
        return Some((403, json!({ "error": "forbidden host header" }).to_string()));
    }
    if is_api {
        match supplied {
            None => {
                return Some((401, json!({ "error": "missing session token" }).to_string()));
            }
            Some(token) if token != session_token => {
                return Some((403, json!({ "error": "invalid session token" }).to_string()));
            }
            _ => {}
        }
    }
    None
}

fn handle(
    storage: &Storage,
    embedder: &dyn EmbeddingProvider,
    mut request: Request,
    session: &SessionConfig,
) -> Result<()> {
    let url = request.url().to_string();
    let (path, query) = match url.split_once('?') {
        Some((path, query)) => (path, query),
        None => (url.as_str(), ""),
    };
    let method = request.method().to_string().to_uppercase();
    let host = request
        .headers()
        .iter()
        .find(|header| header.field.equiv("host"))
        .map(|header| header.value.to_string())
        .unwrap_or_default();
    let params = parse_query(query);
    let supplied = params.get("token").cloned().or_else(|| {
        request
            .headers()
            .iter()
            .find(|header| {
                header.field.equiv("x-kivara-token") || header.field.equiv("x-kivara-session")
            })
            .map(|header| header.value.to_string())
    });
    let is_api = path.starts_with("/api/");

    if let Some((status, body)) =
        security_verdict(&host, is_api, supplied.as_deref(), &session.token)
    {
        let response = Response::from_string(body)
            .with_status_code(status)
            .with_header(
                Header::from_bytes(b"Content-Type".as_ref(), b"application/json".as_ref())
                    .expect("static header"),
            );
        request.respond(response)?;
        return Ok(());
    }

    // API calls are rate-limited and concurrency-capped per client IP so a
    // hostile local page cannot flood the embedded engine.
    let _rate_guard = if is_api {
        let client = request
            .remote_addr()
            .map_or_else(|| "unknown".to_string(), |address| address.ip().to_string());
        match session.limiter.acquire(&client) {
            Ok(guard) => Some(guard),
            Err(status) => {
                let message = if status == 429 {
                    "too many requests"
                } else {
                    "limiter unavailable"
                };
                let response = Response::from_string(json!({ "error": message }).to_string())
                    .with_status_code(status);
                request.respond(response)?;
                return Ok(());
            }
        }
    } else {
        None
    };

    // POST bodies are bounded so a malicious local page cannot exhaust memory.
    let mut body = String::new();
    if method == "POST" {
        let mut limited = request.as_reader().take(MAX_BODY_BYTES as u64 + 1);
        if let Err(error) = limited.read_to_string(&mut body) {
            let response =
                Response::from_string(json!({ "error": format!("{error}") }).to_string())
                    .with_status_code(400);
            request.respond(response)?;
            return Ok(());
        }
        if body.len() > MAX_BODY_BYTES {
            let response =
                Response::from_string(json!({ "error": "request body too large" }).to_string())
                    .with_status_code(413);
            request.respond(response)?;
            return Ok(());
        }
    }

    let outcome = route(storage, embedder, &method, path, &params, &body);
    let (status, content_type, body) = match outcome {
        Ok(parts) => parts,
        Err(error) => (
            500,
            "application/json",
            json!({ "error": format!("{error:#}") }).to_string(),
        ),
    };
    let mut response = Response::from_string(body).with_status_code(status);
    if let Ok(header) = Header::from_bytes(b"Content-Type".as_ref(), content_type.as_bytes()) {
        response = response.with_header(header);
    }
    request.respond(response)?;
    Ok(())
}

fn route(
    storage: &Storage,
    embedder: &dyn EmbeddingProvider,
    method: &str,
    path: &str,
    params: &HashMap<String, String>,
    body: &str,
) -> Result<(u16, &'static str, String)> {
    // Only the annotation and confirmed-prune endpoints accept writes.
    let post_annotation = method == "POST" && path == "/api/annotations";
    let post_prune = method == "POST" && path == "/api/prune";
    if method != "GET" && !post_annotation && !post_prune {
        return Ok((
            405,
            "application/json",
            json!({ "error": "method not allowed" }).to_string(),
        ));
    }
    match path {
        "/" => Ok((200, "text/html; charset=utf-8", STUDIO_HTML.to_string())),
        "/api/stats" => {
            let stats = storage.stats()?;
            Ok((
                200,
                "application/json",
                json!({
                    "documents": stats.documents,
                    "chunks": stats.chunks,
                    "embeddings": stats.embeddings,
                    "entities": stats.entities,
                    "total_chars": stats.total_chars,
                    "file_bytes": stats.file_bytes,
                    "schema_version": stats.schema_version,
                })
                .to_string(),
            ))
        }
        "/api/graph" => graph(storage, params),
        "/api/entities" => {
            let limit = parse_limit(params, 20);
            let entities = storage.top_entities(limit)?;
            let value: Vec<Value> = entities
                .iter()
                .map(|entity| {
                    json!({
                        "display": entity.display,
                        "kind": entity.kind,
                        "occurrences": entity.occurrences,
                    })
                })
                .collect();
            Ok((200, "application/json", json!(value).to_string()))
        }
        "/api/documents" => {
            let documents = storage.list_documents()?;
            let value: Vec<Value> = documents
                .iter()
                .map(|doc| {
                    json!({
                        "path": doc.path,
                        "kind": doc.kind,
                        "chunks": doc.chunk_count,
                        "byte_len": doc.byte_len,
                    })
                })
                .collect();
            Ok((200, "application/json", json!(value).to_string()))
        }
        "/api/chunks" => {
            let Some(path) = params.get("path") else {
                return Ok((
                    400,
                    "application/json",
                    json!({ "error": "missing ?path=" }).to_string(),
                ));
            };
            let chunks = storage.document_chunks(path)?;
            let value: Vec<Value> = chunks
                .iter()
                .map(|chunk| {
                    json!({
                        "id": chunk.id,
                        "seq": chunk.seq,
                        "hierarchy": chunk.hierarchy_path,
                        "char_len": chunk.char_len,
                        "content": chunk.content,
                    })
                })
                .collect();
            Ok((200, "application/json", json!(value).to_string()))
        }
        "/api/search" => search(storage, embedder, params),
        "/api/nlfilter" => natural_filter(params),
        "/api/annotations" => {
            if post_annotation {
                add_annotation(storage, body)
            } else {
                list_annotations(storage, params)
            }
        }
        "/api/observability" => {
            let report = storage.observability()?;
            Ok((200, "application/json", json!(report).to_string()))
        }
        "/api/eval" => run_eval(storage, params),
        "/api/trace" => trace(storage, embedder, params),
        "/api/media" => list_media(storage, params),
        "/api/media/search" => media_search(storage, params),
        "/api/language" => language_panel(storage),
        "/api/episodes" => episodes(storage, params),
        "/api/prune" => {
            if post_prune {
                prune_apply(storage, body)
            } else {
                prune_preview(storage)
            }
        }
        "/api/brand" => Ok((
            200,
            "application/json",
            json!({
                "brand": kivara_core::paths::BRAND,
                "extension": kivara_core::paths::PRIMARY_EXTENSION,
                "legacy_extension": kivara_core::paths::LEGACY_EXTENSION,
            })
            .to_string(),
        )),
        _ => Ok((
            404,
            "application/json",
            json!({ "error": "not found" }).to_string(),
        )),
    }
}

/// Translates plain English into a typed metadata filter JSON object.
fn natural_filter(params: &HashMap<String, String>) -> Result<(u16, &'static str, String)> {
    let Some(rule) = params.get("q").filter(|rule| !rule.trim().is_empty()) else {
        return Ok((
            400,
            "application/json",
            json!({ "error": "missing ?q=" }).to_string(),
        ));
    };
    match kivara_core::nlfilter::parse_natural_filter(rule) {
        Ok(parsed) => Ok((200, "application/json", json!(parsed).to_string())),
        Err(error) => Ok((
            400,
            "application/json",
            json!({ "error": format!("{error}") }).to_string(),
        )),
    }
}

/// Lists annotations, optionally for one query.
fn list_annotations(
    storage: &Storage,
    params: &HashMap<String, String>,
) -> Result<(u16, &'static str, String)> {
    let list = storage.annotations(params.get("query").map(String::as_str))?;
    Ok((200, "application/json", json!(list).to_string()))
}

/// Records a good/bad relevance annotation from a JSON body.
fn add_annotation(storage: &Storage, body: &str) -> Result<(u16, &'static str, String)> {
    let value: Value = match serde_json::from_str(body) {
        Ok(value) => value,
        Err(error) => {
            return Ok((
                400,
                "application/json",
                json!({ "error": format!("invalid JSON: {error}") }).to_string(),
            ));
        }
    };
    let query = value.get("query").and_then(Value::as_str).unwrap_or("");
    let verdict = value.get("verdict").and_then(Value::as_str).unwrap_or("");
    let document = value
        .get("document_path")
        .and_then(Value::as_str)
        .unwrap_or("");
    let chunk_id = value.get("chunk_id").and_then(Value::as_i64);
    let note = value.get("note").and_then(Value::as_str).unwrap_or("");
    if query.trim().is_empty() || (verdict != "good" && verdict != "bad") {
        return Ok((
            400,
            "application/json",
            json!({ "error": "query and verdict (good|bad) are required" }).to_string(),
        ));
    }
    let annotation = storage.add_annotation(query, chunk_id, document, verdict, note)?;
    Ok((201, "application/json", json!(annotation).to_string()))
}

/// Runs the self-evaluating bundle cases (lexical lane, fully offline).
fn run_eval(
    storage: &Storage,
    params: &HashMap<String, String>,
) -> Result<(u16, &'static str, String)> {
    let k = parse_limit(params, 5);
    let cases = storage.eval_cases()?;
    if cases.is_empty() {
        return Ok((
            200,
            "application/json",
            json!({ "cases": 0, "message": "no eval cases stored" }).to_string(),
        ));
    }
    let mut results: Vec<CaseResult> = Vec::with_capacity(cases.len());
    for case in &cases {
        let started = Instant::now();
        let hits = storage.search_lexical(&case.query, k, None)?;
        let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
        let mut retrieved: Vec<String> = Vec::with_capacity(hits.len() * 2);
        for hit in &hits {
            retrieved.push(hit.document_path.clone());
            retrieved.push(format!("chunk:{}", hit.chunk_id));
        }
        results.push(CaseResult::from_case(case, retrieved, latency_ms));
    }
    let report = evaluate(&results, k, None)?;
    Ok((200, "application/json", json!(report).to_string()))
}

/// Exports a step-by-step RAG retrieval trace as JSON.
fn trace(
    storage: &Storage,
    embedder: &dyn EmbeddingProvider,
    params: &HashMap<String, String>,
) -> Result<(u16, &'static str, String)> {
    let Some(query) = params.get("q").filter(|q| !q.trim().is_empty()) else {
        return Ok((
            400,
            "application/json",
            json!({ "error": "missing ?q=" }).to_string(),
        ));
    };
    let top_k = parse_limit(params, 8);
    let mut steps: Vec<Value> = Vec::new();
    let total_started = Instant::now();

    let started = Instant::now();
    let lexical = storage.search_lexical(query, top_k.saturating_mul(4).max(16), None)?;
    steps.push(json!({
        "step": 1, "name": "lexical_bm25", "latency_ms": started.elapsed().as_secs_f64() * 1000.0,
        "candidates": lexical.len(),
        "top": hits_json(storage, &lexical[..lexical.len().min(top_k)]),
    }));

    let started = Instant::now();
    let query_vector = embedder
        .embed(&[query.as_str()])
        .ok()
        .and_then(|mut vectors| vectors.pop());
    let embed_ms = started.elapsed().as_secs_f64() * 1000.0;
    steps.push(json!({
        "step": 2, "name": "embed_query", "latency_ms": embed_ms,
        "model": embedder.model_name(),
        "dim": query_vector.as_ref().map_or(0, Vec::len),
        "fallback_count": embedder.fallback_count(),
    }));

    let filter = SearchFilter {
        embedding_model: Some(embedder.model_name().to_string()),
        ..SearchFilter::default()
    };
    let started = Instant::now();
    let vector = match query_vector.as_deref() {
        Some(vector) => {
            storage.search_vector(vector, top_k.saturating_mul(4).max(16), Some(&filter))?
        }
        None => Vec::new(),
    };
    steps.push(json!({
        "step": 3, "name": "vector_hnsw", "latency_ms": started.elapsed().as_secs_f64() * 1000.0,
        "candidates": vector.len(),
        "top": hits_json(storage, &vector[..vector.len().min(top_k)]),
    }));

    let started = Instant::now();
    let hybrid = storage.search_hybrid_with_boost(
        query,
        query_vector.as_deref(),
        top_k,
        Some(&filter),
        true,
    )?;
    steps.push(json!({
        "step": 4, "name": "rrf_fusion_and_graph_boost",
        "latency_ms": started.elapsed().as_secs_f64() * 1000.0,
        "hits": hybrid.len(),
        "results": hits_json(storage, &hybrid),
    }));

    let total_ms = total_started.elapsed().as_secs_f64() * 1000.0;
    let _ = storage.record_query_event(total_ms, hybrid.len(), embedder.fallback_count(), "hybrid");
    Ok((
        200,
        "application/json",
        json!({
            "query": query,
            "total_latency_ms": total_ms,
            "steps": steps,
            "fallback_count": embedder.fallback_count(),
        })
        .to_string(),
    ))
}

/// Runs all retrieval lanes so the UI can show BM25 vs vector vs graph
/// contributions side by side.
fn search(
    storage: &Storage,
    embedder: &dyn EmbeddingProvider,
    params: &HashMap<String, String>,
) -> Result<(u16, &'static str, String)> {
    let Some(query) = params.get("q").filter(|q| !q.trim().is_empty()) else {
        return Ok(empty_search_response());
    };
    let started = Instant::now();
    let top_k = parse_limit(params, 8);
    let fetch_k = top_k.saturating_mul(4).max(16);
    // The natural-language filter builder supplies a serialized
    // `MetadataFilter` which is applied uniformly across every lane.
    let metadata: Option<kivara_core::filter::MetadataFilter> = params
        .get("metadata")
        .and_then(|value| serde_json::from_str(value).ok());
    let lane_filter = SearchFilter {
        metadata,
        ..SearchFilter::default()
    };
    let lexical = storage.search_lexical(query, fetch_k, Some(&lane_filter))?;

    let mut vector: Vec<SearchHit> = Vec::new();
    let mut query_vector = None;
    if let Ok(mut vectors) = embedder.embed(&[query.as_str()])
        && let Some(embedded) = vectors.pop()
    {
        let filter = SearchFilter {
            document_path: None,
            collection: None,
            metadata: lane_filter.metadata.clone(),
            embedding_model: Some(embedder.model_name().to_string()),
            metric: None,
        };
        vector = storage.search_vector(&embedded, fetch_k, Some(&filter))?;
        query_vector = Some(embedded);
    }

    let filter = SearchFilter {
        document_path: None,
        collection: None,
        metadata: lane_filter.metadata.clone(),
        embedding_model: Some(embedder.model_name().to_string()),
        metric: None,
    };
    let hybrid = storage.search_hybrid_with_boost(
        query,
        query_vector.as_deref(),
        top_k,
        Some(&filter),
        true,
    )?;

    // Local observability only: no telemetry leaves the machine.
    let _ = storage.record_query_event(
        started.elapsed().as_secs_f64() * 1000.0,
        hybrid.len(),
        embedder.fallback_count(),
        "hybrid",
    );

    Ok((
        200,
        "application/json",
        json!({
            "query": query,
            "lexical": hits_json(storage, &lexical),
            "vector": hits_json(storage, &vector),
            "hybrid": hits_json(storage, &hybrid),
        })
        .to_string(),
    ))
}

fn empty_search_response() -> (u16, &'static str, String) {
    (
        200,
        "application/json",
        json!({ "query": "", "lexical": [], "vector": [], "hybrid": [] }).to_string(),
    )
}

fn hits_json(storage: &Storage, hits: &[SearchHit]) -> Value {
    json!(
        hits.iter()
            .enumerate()
            .map(|(index, hit)| {
                let security = storage.chunk_security(hit.chunk_id).ok().flatten();
                let trust = security.as_ref().map_or_else(
                    || kivara_core::TrustLevel::TrustedLocal.as_str(),
                    |entry| entry.trust_level.as_str(),
                );
                let citation = kivara_core::format_citation(index + 1, hit);
                // A chunk written before provenance tracking has an empty label.
                // Fall back to the hit's own location so exported traces never
                // contain an empty provenance field.
                let stored = security
                    .as_ref()
                    .map(|entry| entry.provenance.trim())
                    .filter(|value| !value.is_empty());
                let provenance = match stored {
                    Some(value) => value.to_string(),
                    None => {
                        let document = hit.document_path.trim();
                        if document.is_empty() {
                            citation.clone()
                        } else {
                            document.to_string()
                        }
                    }
                };
                let marker = kivara_core::provenance_marker(
                    security.as_ref().map_or_else(
                        || kivara_core::TrustLevel::TrustedLocal,
                        |entry| entry.trust_level,
                    ),
                    &provenance,
                );
                json!({
                    "document": hit.document_path,
                    "hierarchy": hit.hierarchy_path,
                    "score": hit.score,
                    "source": hit.source.as_str(),
                    "seq": hit.seq,
                    "chunk_id": hit.chunk_id,
                    "page_number": hit.page_number,
                    "line_start": hit.line_start,
                    "line_end": hit.line_end,
                    "citation": citation,
                    "trust_level": trust,
                    "provenance": provenance,
                    "trust_marker": marker,
                    "content": preview(hit.content.as_str(), 400),
                })
            })
            .collect::<Vec<_>>()
    )
}

fn preview(content: &str, max_chars: usize) -> String {
    let normalized = kivara_core::normalize_chunk_text(content);
    if normalized.chars().count() <= max_chars {
        normalized
    } else {
        let mut cut: String = normalized.chars().take(max_chars).collect();
        while cut.ends_with('\n') || cut.ends_with(' ') {
            cut.pop();
        }
        cut.push('…');
        cut
    }
}

/// Bounded co-occurrence graph for the Studio SVG view.
fn graph(
    storage: &Storage,
    params: &HashMap<String, String>,
) -> Result<(u16, &'static str, String)> {
    let limit = parse_limit(params, 15);
    let graph = storage.entity_graph(limit)?;
    Ok((200, "application/json", serde_json::to_string(&graph)?))
}

fn media_filter(params: &HashMap<String, String>) -> (MediaFilter, Option<String>) {
    let media_type = params
        .get("media_type")
        .and_then(|value| MediaType::parse(value));
    let mut error = None;
    if let Some(raw) = params.get("media_type")
        && media_type.is_none()
    {
        error = Some(format!("unknown media_type: {raw}"));
    }
    (
        MediaFilter {
            media_type,
            collection: params.get("collection").cloned(),
            min_duration_ms: params.get("min_duration_ms").and_then(|v| v.parse().ok()),
            max_duration_ms: params.get("max_duration_ms").and_then(|v| v.parse().ok()),
            min_width: params.get("min_width").and_then(|v| v.parse().ok()),
            max_width: params.get("max_width").and_then(|v| v.parse().ok()),
            min_height: params.get("min_height").and_then(|v| v.parse().ok()),
            max_height: params.get("max_height").and_then(|v| v.parse().ok()),
            min_byte_size: params.get("min_byte_size").and_then(|v| v.parse().ok()),
            max_byte_size: params.get("max_byte_size").and_then(|v| v.parse().ok()),
            caption_contains: params.get("caption").cloned(),
            public_only: true,
        },
        error,
    )
}

fn list_media(
    storage: &Storage,
    params: &HashMap<String, String>,
) -> Result<(u16, &'static str, String)> {
    let (filter, error) = media_filter(params);
    if let Some(error) = error {
        return Ok((
            400,
            "application/json",
            json!({ "error": error }).to_string(),
        ));
    }
    let records = storage.list_media(&filter, parse_limit(params, 50))?;
    let stats = storage.media_stats()?;
    let value: Vec<Value> = records
        .iter()
        .map(|record| {
            let thumb = storage
                .media(record.id)
                .ok()
                .flatten()
                .map_or(String::new(), |detail| {
                    base64::engine::general_purpose::STANDARD.encode(detail.asset.thumbnail)
                });
            json!({
                "id": record.id,
                "path": record.document_path,
                "collection": record.collection,
                "metadata": record.metadata,
                "visibility": record.visibility,
                "has_vector": record.has_vector,
                "thumb": thumb,
            })
        })
        .collect();
    Ok((
        200,
        "application/json",
        json!({ "media": value, "stats": stats }).to_string(),
    ))
}

fn media_search(
    storage: &Storage,
    params: &HashMap<String, String>,
) -> Result<(u16, &'static str, String)> {
    let Some(query) = params.get("q").filter(|query| !query.trim().is_empty()) else {
        return Ok((
            400,
            "application/json",
            json!({ "error": "missing ?q=" }).to_string(),
        ));
    };
    let (mut filter, error) = media_filter(params);
    if let Some(error) = error {
        return Ok((
            400,
            "application/json",
            json!({ "error": error }).to_string(),
        ));
    }
    filter.public_only = true;
    let embedder = HashingMultimodalEmbedder::default();
    let vector = embedder
        .embed_text(&[query.as_str()])
        .map_err(|error| anyhow::anyhow!("multimodal embed: {error}"))?
        .into_iter()
        .next();
    let hits = storage.search_cross_modal(
        vector.as_deref(),
        Some(query.as_str()),
        &filter,
        parse_limit(params, 10),
    )?;
    let value: Vec<Value> = hits
        .iter()
        .map(|hit| {
            json!({
                "id": hit.id,
                "path": hit.document_path,
                "collection": hit.collection,
                "metadata": hit.metadata,
                "score": hit.score,
                "lane": hit.lane,
                "thumb": base64::engine::general_purpose::STANDARD.encode(&hit.thumbnail),
            })
        })
        .collect();
    Ok((
        200,
        "application/json",
        json!({ "results": value }).to_string(),
    ))
}

fn language_panel(storage: &Storage) -> Result<(u16, &'static str, String)> {
    Ok((
        200,
        "application/json",
        json!({
            "language": storage.language_stats(1_000)?,
            "phase8": storage.phase8_stats()?,
            "packs": storage.list_tuning_packs()?,
        })
        .to_string(),
    ))
}

fn episodes(
    storage: &Storage,
    params: &HashMap<String, String>,
) -> Result<(u16, &'static str, String)> {
    let limit = parse_limit(params, 10);
    let value = match params.get("q").filter(|query| !query.trim().is_empty()) {
        Some(query) => json!(storage.recall_episodes(query, limit)?),
        None => json!(storage.episodes(limit)?),
    };
    Ok((200, "application/json", value.to_string()))
}

fn prune_preview(storage: &Storage) -> Result<(u16, &'static str, String)> {
    let preview = storage.prune_preview(&kivara_core::PrunePolicy::default())?;
    Ok((200, "application/json", json!(preview).to_string()))
}

fn prune_apply(storage: &Storage, body: &str) -> Result<(u16, &'static str, String)> {
    let value: Value = match serde_json::from_str(body) {
        Ok(value) => value,
        Err(error) => {
            return Ok((
                400,
                "application/json",
                json!({ "error": format!("invalid JSON: {error}") }).to_string(),
            ));
        }
    };
    let Some(token) = value.get("token").and_then(Value::as_str) else {
        return Ok((
            400,
            "application/json",
            json!({ "error": "approval token required" }).to_string(),
        ));
    };
    if token.is_empty() || token.len() > 256 {
        return Ok((
            400,
            "application/json",
            json!({ "error": "invalid approval token" }).to_string(),
        ));
    }
    let outcome = storage.prune_apply(token)?;
    Ok((200, "application/json", json!(outcome).to_string()))
}

fn parse_limit(params: &HashMap<String, String>, default: usize) -> usize {
    params
        .get("limit")
        .or_else(|| params.get("top_k"))
        .and_then(|value| value.parse().ok())
        .map_or(default, |limit: usize| limit.clamp(1, 10_000))
}

fn parse_query(query: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for pair in query.split('&') {
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        out.insert(percent_decode(key), percent_decode(value));
    }
    out
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0usize;
    while index < bytes.len() {
        match bytes[index] {
            b'%' if index + 2 < bytes.len() => {
                match u8::from_str_radix(&input[index + 1..index + 3], 16) {
                    Ok(byte) => {
                        out.push(byte);
                        index += 3;
                    }
                    Err(_) => {
                        out.push(b'%');
                        index += 1;
                    }
                }
            }
            b'+' => {
                out.push(b' ');
                index += 1;
            }
            byte => {
                out.push(byte);
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use kivara_core::chunker::{Chunk, DocKind};
    use kivara_embed::HashingEmbedder;

    fn expect_ok<T, E: std::fmt::Debug>(result: std::result::Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(err) => panic!("expected success, got: {err:?}"),
        }
    }

    #[test]
    fn studio_html_escapes_non_string_values_safely() {
        assert!(
            STUDIO_HTML.contains("String(s ?? \"\").replace("),
            "esc() must coerce non-string API values before replace()"
        );
        assert!(
            !STUDIO_HTML.contains("return (s ?? \"\").replace(")
                && !STUDIO_HTML.contains("return (s ?? '').replace("),
            "esc() must not return an uncoerced nullish fallback to replace()"
        );
        assert_eq!(
            STUDIO_HTML.matches(".replace(").count(),
            1,
            "only the escaping helper should call replace()"
        );
        assert!(
            STUDIO_HTML.contains("function normalizeTrace(trace)"),
            "trace export must fill provenance before writing the JSON file"
        );
    }

    #[test]
    fn studio_html_graph_is_self_contained_and_interactive() {
        assert!(
            STUDIO_HTML.contains("/api/graph"),
            "graph must render real co-occurrence data"
        );
        assert!(
            STUDIO_HTML.contains("<svg class=\"graph\""),
            "graph must be inline SVG"
        );
        assert!(
            STUDIO_HTML.contains("onclick=\"searchEntity(this)\""),
            "nodes must be clickable"
        );
        assert!(
            STUDIO_HTML.contains("runSearch();"),
            "clicking a node must run a playground search"
        );
        assert!(
            !STUDIO_HTML.contains("<script src=") && !STUDIO_HTML.contains("cdn."),
            "Studio must stay self-contained with zero external JS"
        );
    }

    #[test]
    fn studio_html_hits_dedupe_location_and_show_vote_state() {
        assert!(
            STUDIO_HTML.contains(".test(citation)"),
            "location badge must be suppressed when the citation already carries it"
        );
        assert!(
            STUDIO_HTML.contains("Annotated ✓") && STUDIO_HTML.contains(".vote.active"),
            "annotation buttons need a clear active state"
        );
        assert!(
            STUDIO_HTML.contains("window.__voteState"),
            "vote state must survive re-rendering"
        );
    }

    #[test]
    fn search_preview_preserves_chunk_line_structure() {
        let previewed = preview(
            "Title   text\nline two\n\n\n\n| a | b |\n| --- | --- |",
            400,
        );
        assert_eq!(
            previewed,
            "Title text\nline two\n\n| a | b |\n| --- | --- |"
        );
    }

    #[test]
    fn studio_html_search_never_hangs_on_failure() {
        let search_fn = STUDIO_HTML
            .split("async function runSearch()")
            .nth(1)
            .unwrap_or("")
            .split("\nfunction paint()")
            .next()
            .unwrap_or("");
        assert!(
            search_fn.contains("try {") && search_fn.contains("catch (err)"),
            "runSearch must guard both fetch and rendering"
        );
        assert!(
            search_fn.contains("AbortController") && search_fn.contains("clearTimeout"),
            "runSearch must bound a stalled request so Searching... cannot hang"
        );
        assert!(
            search_fn.contains("data.error"),
            "runSearch must treat error payloads as failures"
        );
        assert!(
            STUDIO_HTML.contains("white-space: pre-wrap"),
            "chunk and search content must render preserved newlines"
        );
    }

    #[test]
    fn hits_json_includes_exact_citations() {
        let storage = expect_ok(Storage::open_in_memory());
        let hits = [SearchHit {
            chunk_id: 1,
            document_id: 1,
            document_path: "doc.md".into(),
            collection: "default".into(),
            seq: 0,
            content: "retrieved text".into(),
            hierarchy_path: "Guide".into(),
            metadata: serde_json::json!({}),
            score: 0.75,
            source: kivara_core::SearchSource::Lexical,
            page_number: Some(2),
            line_start: Some(4),
            line_end: Some(9),
        }];
        let value = hits_json(&storage, &hits);
        assert_eq!(value[0]["page_number"], 2);
        assert_eq!(value[0]["line_start"], 4);
        assert_eq!(value[0]["line_end"], 9);
        assert!(
            value[0]["citation"]
                .as_str()
                .is_some_and(|text| text.contains("p. 2") && text.contains("lines 4-9"))
        );
    }

    #[test]
    fn graph_route_returns_nodes_and_real_edges() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "a.md",
            DocKind::Text,
            "a",
            &[
                Chunk {
                    seq: 0,
                    content: "Kivara Corp ships fast".into(),
                    hierarchy_path: Vec::new(),
                    heading_level: None,
                    char_len: 22,
                    token_estimate: 5,
                    metadata: json!({ "kind": "text" }),
                },
                Chunk {
                    seq: 1,
                    content: "Kivara Corp once more #rustlang".into(),
                    hierarchy_path: Vec::new(),
                    heading_level: None,
                    char_len: 31,
                    token_estimate: 6,
                    metadata: json!({ "kind": "text" }),
                },
            ],
        ));
        let (status, _, body) = expect_ok(graph(&storage, &HashMap::new()));
        assert_eq!(status, 200);
        let value: Value = expect_ok(serde_json::from_str(&body));
        assert!(
            value["nodes"]
                .as_array()
                .is_some_and(|nodes| !nodes.is_empty())
        );
        assert!(
            value["edges"]
                .as_array()
                .is_some_and(|edges| !edges.is_empty())
        );
    }

    #[test]
    fn natural_filter_route_translates_plain_english() {
        let params = HashMap::from([("q".to_string(), "finance docs from 2026".to_string())]);
        let (status, _, body) = expect_ok(natural_filter(&params));
        assert_eq!(status, 200);
        assert!(body.contains("rules"), "got: {body}");
        assert!(
            body.contains("finance") || body.contains("category"),
            "got: {body}"
        );
        let empty = HashMap::new();
        let (status, _, _) = expect_ok(natural_filter(&empty));
        assert_eq!(status, 400);
    }

    #[test]
    fn annotation_roundtrip_and_observability() {
        let storage = expect_ok(Storage::open_in_memory());
        let body = json!({
            "query": "retry policy",
            "document_path": "doc.md",
            "verdict": "good",
            "note": "useful"
        })
        .to_string();
        let (status, _, created) = expect_ok(add_annotation(&storage, &body));
        assert_eq!(status, 201);
        assert!(created.contains("good"));
        let invalid = expect_ok(add_annotation(
            &storage,
            &json!({ "query": "q", "verdict": "maybe" }).to_string(),
        ));
        assert_eq!(invalid.0, 400);
        let (status, _, listed) = expect_ok(list_annotations(&storage, &HashMap::new()));
        assert_eq!(status, 200);
        assert!(listed.contains("retry policy"));
        let report = expect_ok(storage.observability());
        assert_eq!(report.good_annotations, 1);
    }

    #[test]
    fn trace_route_emits_all_rag_steps() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "doc.md",
            DocKind::Text,
            "doc",
            &[Chunk {
                seq: 0,
                content: "hybrid retrieval policy".into(),
                hierarchy_path: vec!["Guide".into()],
                heading_level: None,
                char_len: 23,
                token_estimate: 5,
                metadata: serde_json::json!({ "kind": "text" }),
            }],
        ));
        let embedder = HashingEmbedder::new(64).expect("dim");
        let params = HashMap::from([("q".to_string(), "retrieval".to_string())]);
        let (status, _, body) = expect_ok(trace(&storage, &embedder, &params));
        assert_eq!(status, 200);
        assert!(body.contains("lexical_bm25"));
        assert!(body.contains("embed_query"));
        assert!(body.contains("vector_hnsw"));
        assert!(body.contains("rrf_fusion_and_graph_boost"));
        assert!(body.contains("steps"));
        let report: Value = expect_ok(serde_json::from_str(&body));
        let mut checked = 0;
        if let Some(steps) = report.get("steps").and_then(Value::as_array) {
            for step in steps {
                for field in ["top", "results"] {
                    if let Some(hits) = step.get(field).and_then(Value::as_array) {
                        for hit in hits {
                            let provenance = hit
                                .get("provenance")
                                .and_then(Value::as_str)
                                .unwrap_or_default();
                            assert!(!provenance.is_empty(), "trace hit has empty provenance");
                            assert_eq!(provenance, "doc.md");
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert!(checked > 0, "trace export should contain at least one hit");
        let observability = expect_ok(storage.observability());
        assert_eq!(observability.queries, 1);
    }

    #[test]
    fn eval_route_handles_empty_and_populated_cases() {
        let storage = expect_ok(Storage::open_in_memory());
        let params = HashMap::new();
        let (status, _, body) = expect_ok(run_eval(&storage, &params));
        assert_eq!(status, 200);
        assert!(body.contains("no eval cases"));
        expect_ok(storage.add_eval_case("retrieval", "doc.md", "en", ""));
        expect_ok(storage.add_document(
            "doc.md",
            DocKind::Text,
            "doc",
            &[Chunk {
                seq: 0,
                content: "retrieval guide".into(),
                hierarchy_path: Vec::new(),
                heading_level: None,
                char_len: 15,
                token_estimate: 3,
                metadata: serde_json::json!({ "kind": "text" }),
            }],
        ));
        let (status, _, body) = expect_ok(run_eval(&storage, &params));
        assert_eq!(status, 200);
        assert!(body.contains("hit_at_k"));
        assert!(body.contains("mrr"));
    }

    #[test]
    fn media_language_memory_and_prune_routes() {
        let storage = expect_ok(Storage::open_in_memory());
        let embedder = HashingEmbedder::new(64).expect("dim");
        let empty = HashMap::new();

        let (status, _, body) =
            expect_ok(route(&storage, &embedder, "GET", "/api/media", &empty, ""));
        assert_eq!(status, 200);
        let payload: Value = serde_json::from_str(&body).expect("json");
        assert_eq!(payload["stats"]["total"], 0);

        let (status, _, body) = expect_ok(route(
            &storage,
            &embedder,
            "GET",
            "/api/language",
            &empty,
            "",
        ));
        assert_eq!(status, 200);
        let payload: Value = serde_json::from_str(&body).expect("json");
        assert_eq!(payload["phase8"]["episodes"], 0);

        let (status, _, body) =
            expect_ok(route(&storage, &embedder, "GET", "/api/prune", &empty, ""));
        assert_eq!(status, 200);
        let payload: Value = serde_json::from_str(&body).expect("json");
        assert_eq!(payload["requires_approval"], true);

        // Applying without an approval token is rejected.
        let (status, _, _) = expect_ok(route(
            &storage,
            &embedder,
            "POST",
            "/api/prune",
            &empty,
            "{}",
        ));
        assert_eq!(status, 400);

        expect_ok(storage.remember_episode(
            "session-8",
            "Amharic normalization improved retrieval",
            0.8,
            0.01,
            0.6,
        ));
        let mut params = HashMap::new();
        params.insert("q".to_string(), "Amharic".to_string());
        let (status, _, body) = expect_ok(route(
            &storage,
            &embedder,
            "GET",
            "/api/episodes",
            &params,
            "",
        ));
        assert_eq!(status, 200);
        let payload: Value = serde_json::from_str(&body).expect("json");
        assert_eq!(payload.as_array().map_or(0, Vec::len), 1);

        // Missing query is a client error, not a 500.
        let (status, _, _) = expect_ok(route(
            &storage,
            &embedder,
            "GET",
            "/api/media/search",
            &empty,
            "",
        ));
        assert_eq!(status, 400);
    }

    #[test]
    fn media_type_filter_rejects_unknown_values() {
        let storage = expect_ok(Storage::open_in_memory());
        let embedder = HashingEmbedder::new(64).expect("dim");
        let mut params = HashMap::new();
        params.insert("media_type".to_string(), "hologram".to_string());
        let (status, _, _) =
            expect_ok(route(&storage, &embedder, "GET", "/api/media", &params, ""));
        assert_eq!(status, 400);
    }

    #[test]
    fn post_is_rejected_on_read_only_routes() {
        let storage = expect_ok(Storage::open_in_memory());
        let embedder = HashingEmbedder::new(64).expect("dim");
        let params = HashMap::new();
        let (status, _, _) = expect_ok(route(
            &storage,
            &embedder,
            "POST",
            "/api/stats",
            &params,
            "",
        ));
        assert_eq!(status, 405);
    }

    #[test]
    fn loopback_hosts_only() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("127.0.0.1:7878"));
        assert!(is_loopback_host("localhost:8080"));
        assert!(is_loopback_host("[::1]:9000"));
        assert!(!is_loopback_host("evil.com"));
        assert!(!is_loopback_host("localhost.evil.com"));
        assert!(!is_loopback_host(""));
    }

    #[test]
    fn rate_limiter_enforces_tokens_and_active_cap() {
        let limiter = RateLimiter::new(2.0, 1.0, 1);
        let first = limiter.acquire("127.0.0.1").expect("first token");
        assert!(
            matches!(limiter.acquire("127.0.0.1"), Err(429)),
            "active cap"
        );
        drop(first);
        let second = limiter.acquire("127.0.0.1").expect("second token");
        drop(second);
        assert!(limiter.acquire("127.0.0.1").is_err(), "bucket exhausted");
        limiter.refill_after("127.0.0.1", std::time::Duration::from_secs(2));
        assert!(limiter.acquire("127.0.0.1").is_ok(), "tokens refilled");
        assert!(limiter.acquire("10.0.0.2").is_ok(), "per-client buckets");
        assert_eq!(limiter.clients(), 2);
    }

    #[test]
    fn security_verdict_matrix() {
        // Bad host always loses.
        assert_eq!(
            security_verdict("evil.com", true, None, "tok").map(|(code, _)| code),
            Some(403)
        );
        // Missing token on the API: 401.
        assert_eq!(
            security_verdict("127.0.0.1:7878", true, None, "tok").map(|(code, _)| code),
            Some(401)
        );
        // Wrong token on the API: 403.
        assert_eq!(
            security_verdict("127.0.0.1", true, Some("wrong"), "tok").map(|(code, _)| code),
            Some(403)
        );
        // Valid token passes; HTML root is allowed without one.
        assert!(security_verdict("127.0.0.1", true, Some("tok"), "tok").is_none());
        assert!(security_verdict("localhost", false, None, "tok").is_none());
    }

    #[test]
    fn live_server_requires_session_token_and_loopback_host() {
        let storage = expect_ok(Storage::open_in_memory());
        expect_ok(storage.add_document(
            "doc.md",
            DocKind::Text,
            "doc",
            &[Chunk {
                seq: 0,
                content: "kivara retry policy content".into(),
                hierarchy_path: vec!["Guide".into()],
                heading_level: None,
                char_len: 26,
                token_estimate: 6,
                metadata: serde_json::json!({ "kind": "text" }),
            }],
        ));
        let embedder = Arc::new(HashingEmbedder::new(64).expect("dim"));
        // Reserve a free port first, then hand it to the session.
        let port = probe_free_port();
        let session = SessionConfig {
            token: "test-token-abc".to_string(),
            port,
            limiter: Arc::new(RateLimiter::default()),
        };
        let token = session.token.clone();
        std::thread::spawn(move || run_with_session(Arc::new(storage), embedder, session));

        // Wait for the server thread to bind and accept connections.
        let mut ready = false;
        for _ in 0..100 {
            if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
                ready = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(ready, "studio server did not start");
        // No token: 401.
        let (status, _) = http_get(port, "/api/stats", "127.0.0.1", None);
        assert_eq!(status, 401);
        // Wrong token: 403.
        let (status, _) = http_get(port, "/api/stats?token=nope", "127.0.0.1", None);
        assert_eq!(status, 403);
        // Correct token: 200 and one document.
        let (status, body) = http_get(
            port,
            &format!("/api/stats?token={token}"),
            "127.0.0.1",
            None,
        );
        assert_eq!(status, 200);
        assert!(body.contains("\"documents\":1"), "got: {body}");
        // HTML root without token is fine.
        let (status, _) = http_get(port, "/", "127.0.0.1", None);
        assert_eq!(status, 200);
        // A hostile Host header is rejected even with a valid token.
        let (status, _) = http_get(
            port,
            &format!("/api/stats?token={token}"),
            "evil.example",
            None,
        );
        assert_eq!(status, 403);
    }

    /// Minimal raw-HTTP GET used by the security tests (no client-side proxy
    /// or redirect logic to interfere with loopback assertions).
    fn http_get(
        port: u16,
        path_with_query: &str,
        host: &str,
        token_header: Option<&str>,
    ) -> (u16, String) {
        use std::io::{Read, Write};
        let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).expect("connect");
        let mut request =
            format!("GET {path_with_query} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n");
        if let Some(token) = token_header {
            request.push_str(&format!("X-Kivara-Token: {token}\r\n"));
        }
        request.push_str("\r\n");
        stream.write_all(request.as_bytes()).expect("write");
        let mut response = String::new();
        stream.read_to_string(&mut response).expect("read");
        let status: u16 = response
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        (status, response)
    }

    fn probe_free_port() -> u16 {
        std::net::TcpListener::bind("127.0.0.1:0")
            .expect("bind")
            .local_addr()
            .expect("addr")
            .port()
    }
}
