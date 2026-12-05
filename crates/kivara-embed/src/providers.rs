//! Multi-cloud embedding providers and the China/custom Hugging Face mirror.
//!
//! All remote providers implement the single [`EmbeddingProvider`] trait, so
//! [`AdaptiveFallbackEmbedder`], the CLI and the cost estimator can treat
//! Gemini, Voyage, Cohere, Jina, OpenAI and Ollama identically. Every adapter
//! is pure Rust (`ureq`) and needs no Python runtime.
//!
//! The Hugging Face adapter does **not** mutate the process environment
//! (which is `unsafe` in edition 2024). Instead [`HfMirror`] downloads model
//! files itself from `KIVARA_HF_ENDPOINT` / `HF_ENDPOINT` into a local
//! directory that `FastEmbedProvider::from_local_model` can open offline.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Value, json};

use crate::{EmbedError, EmbeddingProvider};

/// Maximum bytes accepted for a single downloaded model file (2 GiB).
pub const MAX_MODEL_FILE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Default remote batch size used by every cloud adapter.
pub const DEFAULT_PROVIDER_BATCH_SIZE: usize = 32;

/// Unified provider selector exposed by the CLI and the bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderKind {
    /// Local ONNX via `fastembed` (offline after the model is cached).
    Onnx,
    /// Deterministic feature hashing (always offline).
    Hashing,
    /// OpenAI `/v1/embeddings`.
    OpenAI,
    /// Google Gemini `models/{model}:batchEmbedContents`.
    Gemini,
    /// Voyage AI `/v1/embeddings`.
    Voyage,
    /// Cohere v2 `/embed`.
    Cohere,
    /// Jina AI multilingual `/v1/embeddings`.
    Jina,
    /// Ollama's OpenAI-compatible `/v1` endpoint.
    Ollama,
}

impl ProviderKind {
    /// Parses a provider name, accepting common aliases.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "onnx" | "local" | "fastembed" => Some(Self::Onnx),
            "hashing" | "hash" | "mock" => Some(Self::Hashing),
            "openai" | "remote" => Some(Self::OpenAI),
            "gemini" | "google" => Some(Self::Gemini),
            "voyage" | "voyageai" => Some(Self::Voyage),
            "cohere" => Some(Self::Cohere),
            "jina" | "jinaai" => Some(Self::Jina),
            "ollama" => Some(Self::Ollama),
            _ => None,
        }
    }

    /// Canonical CLI name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Onnx => "onnx",
            Self::Hashing => "hashing",
            Self::OpenAI => "openai",
            Self::Gemini => "gemini",
            Self::Voyage => "voyage",
            Self::Cohere => "cohere",
            Self::Jina => "jina",
            Self::Ollama => "ollama",
        }
    }

    /// Recommended default model for this provider.
    #[must_use]
    pub const fn default_model(self) -> &'static str {
        match self {
            Self::Onnx | Self::Hashing => "local",
            Self::OpenAI => "text-embedding-3-small",
            Self::Gemini => "gemini-embedding-001",
            Self::Voyage => "voyage-3.5",
            Self::Cohere => "embed-english-v3.0",
            Self::Jina => "jina-embeddings-v3",
            Self::Ollama => "nomic-embed-text",
        }
    }

    /// Typical output dimension of the default model.
    #[must_use]
    pub const fn default_dim(self) -> usize {
        match self {
            Self::Onnx => 384,
            Self::Hashing => 256,
            Self::OpenAI => 1536,
            Self::Gemini | Self::Jina | Self::Voyage => 1024,
            Self::Cohere => 1024,
            Self::Ollama => 768,
        }
    }

    /// Default base URL (without a trailing slash).
    #[must_use]
    pub const fn default_endpoint(self) -> &'static str {
        match self {
            Self::Onnx | Self::Hashing => "",
            Self::OpenAI => "https://api.openai.com/v1",
            Self::Gemini => "https://generativelanguage.googleapis.com/v1beta",
            Self::Voyage => "https://api.voyageai.com/v1",
            Self::Cohere => "https://api.cohere.com/v2",
            Self::Jina => "https://api.jina.ai/v1",
            Self::Ollama => "http://localhost:11434/v1",
        }
    }

    /// Environment variable holding the API key for this provider.
    #[must_use]
    pub const fn api_key_env(self) -> &'static str {
        match self {
            Self::Gemini => "GEMINI_API_KEY",
            Self::Voyage => "VOYAGE_API_KEY",
            Self::Cohere => "COHERE_API_KEY",
            Self::Jina => "JINA_API_KEY",
            Self::OpenAI => "OPENAI_API_KEY",
            _ => "",
        }
    }

    /// `true` when this provider performs network requests.
    #[must_use]
    pub const fn is_remote(self) -> bool {
        !matches!(self, Self::Onnx | Self::Hashing)
    }
}

/// Wire protocol understood by [`RestEmbedder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Protocol {
    /// `{"model","input"}` → `data[].embedding` (OpenAI, Voyage, Jina, Ollama).
    OpenAi,
    /// `{"requests":[{"content":{"parts":[{"text"}]}}]}` → `embeddings[].values`.
    Gemini,
    /// `{"model","texts","input_type"}` → `embeddings.float` (Cohere v2).
    Cohere,
}

impl Protocol {
    const fn for_kind(kind: ProviderKind) -> Self {
        match kind {
            ProviderKind::Gemini => Self::Gemini,
            ProviderKind::Cohere => Self::Cohere,
            _ => Self::OpenAi,
        }
    }
}

/// Resolved configuration of one remote provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderConfig {
    /// Selected provider.
    pub kind: ProviderKind,
    /// Base endpoint URL.
    pub endpoint: String,
    /// Model identifier.
    pub model: String,
    /// API key (read from the provider's environment variable by default).
    pub api_key: Option<String>,
    /// Expected vector dimension; every response is validated against it.
    pub dim: usize,
    /// Inputs per HTTP request.
    pub batch_size: usize,
}

impl ProviderConfig {
    /// Builds a configuration from `kind` defaults plus environment overrides.
    ///
    /// Recognized variables: `KIVARA_<PROVIDER>_ENDPOINT`,
    /// `KIVARA_<PROVIDER>_MODEL`, `KIVARA_<PROVIDER>_DIM`,
    /// `KIVARA_<PROVIDER>_KEY` / `KIVARA_API_KEY`, the provider's native key
    /// variable (`GEMINI_API_KEY`, `VOYAGE_API_KEY`, ...), and the legacy
    /// `KIVARA_REMOTE_*` variables for OpenAI-compatible setups.
    #[must_use]
    pub fn from_env(kind: ProviderKind) -> Self {
        let prefix = match kind {
            ProviderKind::OpenAI => "KIVARA_OPENAI",
            ProviderKind::Gemini => "KIVARA_GEMINI",
            ProviderKind::Voyage => "KIVARA_VOYAGE",
            ProviderKind::Cohere => "KIVARA_COHERE",
            ProviderKind::Jina => "KIVARA_JINA",
            ProviderKind::Ollama => "KIVARA_OLLAMA",
            ProviderKind::Onnx | ProviderKind::Hashing => "KIVARA_LOCAL",
        };
        let env = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        let endpoint = env(&format!("{prefix}_ENDPOINT"))
            .or_else(|| {
                if matches!(kind, ProviderKind::OpenAI) {
                    env("KIVARA_REMOTE_ENDPOINT")
                } else {
                    None
                }
            })
            .unwrap_or_else(|| kind.default_endpoint().to_string());
        let model = env(&format!("{prefix}_MODEL"))
            .or_else(|| {
                if matches!(kind, ProviderKind::OpenAI) {
                    env("KIVARA_REMOTE_MODEL")
                } else {
                    None
                }
            })
            .unwrap_or_else(|| kind.default_model().to_string());
        let dim = env(&format!("{prefix}_DIM"))
            .or_else(|| {
                if matches!(kind, ProviderKind::OpenAI) {
                    env("KIVARA_REMOTE_DIM")
                } else {
                    None
                }
            })
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|dim| *dim > 0)
            .unwrap_or_else(|| kind.default_dim());
        let api_key = env(&format!("{prefix}_KEY"))
            .or_else(|| env("KIVARA_API_KEY"))
            .or_else(|| {
                let native = kind.api_key_env();
                if native.is_empty() { None } else { env(native) }
            });
        let batch_size = env("KIVARA_REMOTE_BATCH_SIZE")
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|size| *size > 0)
            .unwrap_or(DEFAULT_PROVIDER_BATCH_SIZE);
        Self {
            kind,
            endpoint,
            model,
            api_key,
            dim,
            batch_size,
        }
    }

    /// Instantiates the configured REST embedder.
    ///
    /// # Errors
    /// Fails on an empty endpoint/model, a zero dimension or a non-remote
    /// provider kind.
    pub fn build(self) -> Result<Arc<dyn EmbeddingProvider>, EmbedError> {
        if !self.kind.is_remote() {
            return Err(EmbedError::InvalidConfig(format!(
                "{} is a local provider and has no REST adapter",
                self.kind.as_str()
            )));
        }
        Ok(Arc::new(RestEmbedder::new(self)?))
    }
}

/// REST embedding adapter for all cloud providers.
#[derive(Debug, Clone)]
pub struct RestEmbedder {
    config: ProviderConfig,
    protocol: Protocol,
}

impl RestEmbedder {
    /// Creates an adapter from a resolved configuration.
    ///
    /// # Errors
    /// Fails when the endpoint or model is empty or `dim` is zero.
    pub fn new(config: ProviderConfig) -> Result<Self, EmbedError> {
        if config.endpoint.trim().is_empty() {
            return Err(EmbedError::InvalidConfig(
                "endpoint must not be empty".into(),
            ));
        }
        if config.model.trim().is_empty() {
            return Err(EmbedError::InvalidConfig("model must not be empty".into()));
        }
        if config.dim == 0 {
            return Err(EmbedError::InvalidConfig(
                "dim must be greater than zero".into(),
            ));
        }
        let protocol = Protocol::for_kind(config.kind);
        Ok(Self { config, protocol })
    }

    /// Configuration used by this adapter.
    #[must_use]
    pub const fn config(&self) -> &ProviderConfig {
        &self.config
    }

    fn url(&self) -> String {
        let base = self.config.endpoint.trim_end_matches('/');
        let model = self.config.model.trim_start_matches("models/");
        match self.protocol {
            Protocol::OpenAi => format!("{base}/embeddings"),
            Protocol::Gemini => format!("{base}/models/{model}:batchEmbedContents"),
            Protocol::Cohere => format!("{base}/embed"),
        }
    }

    fn request_body(&self, batch: &[&str]) -> Value {
        match self.protocol {
            Protocol::OpenAi => json!({
                "model": self.config.model,
                "input": batch,
            }),
            Protocol::Gemini => {
                let model = format!("models/{}", self.config.model.trim_start_matches("models/"));
                let requests: Vec<Value> = batch
                    .iter()
                    .map(|text| {
                        json!({
                            "model": model,
                            "content": { "parts": [{ "text": text }] },
                        })
                    })
                    .collect();
                json!({ "requests": requests })
            }
            Protocol::Cohere => json!({
                "model": self.config.model,
                "texts": batch,
                "input_type": "search_document",
                "embedding_types": ["float"],
            }),
        }
    }

    fn parse_response(&self, value: &Value, expected: usize) -> Result<Vec<Vec<f32>>, EmbedError> {
        let raw: Vec<Value> = match self.protocol {
            Protocol::OpenAi => value
                .get("data")
                .and_then(Value::as_array)
                .cloned()
                .ok_or_else(|| EmbedError::Backend("response is missing the data array".into()))?,
            Protocol::Gemini => value
                .get("embeddings")
                .and_then(Value::as_array)
                .cloned()
                .ok_or_else(|| {
                    EmbedError::Backend("response is missing the embeddings array".into())
                })?,
            Protocol::Cohere => {
                let embeddings = value
                    .get("embeddings")
                    .ok_or_else(|| EmbedError::Backend("response is missing embeddings".into()))?;
                match embeddings {
                    Value::Array(items) => items.clone(),
                    Value::Object(object) => object
                        .get("float")
                        .and_then(Value::as_array)
                        .cloned()
                        .ok_or_else(|| {
                            EmbedError::Backend(
                                "Cohere response is missing embeddings.float".into(),
                            )
                        })?,
                    _ => {
                        return Err(EmbedError::Backend(
                            "Cohere embeddings have an unexpected shape".into(),
                        ));
                    }
                }
            }
        };
        if raw.len() != expected {
            return Err(EmbedError::Backend(format!(
                "provider returned {} vectors for {expected} inputs",
                raw.len()
            )));
        }
        raw.into_iter()
            .map(|item| {
                let values = match self.protocol {
                    Protocol::OpenAi => item.get("embedding"),
                    Protocol::Gemini => item.get("values"),
                    Protocol::Cohere => match &item {
                        Value::Array(_) => Some(&item),
                        _ => item.get("float").or(Some(&item)),
                    },
                }
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    EmbedError::Backend("response item has no embedding array".into())
                })?;
                let vector: Vec<f32> = values
                    .iter()
                    .filter_map(Value::as_f64)
                    .map(|value| value as f32)
                    .collect();
                if vector.len() != self.config.dim {
                    return Err(EmbedError::Backend(format!(
                        "model {} returned dimension {} but {} was configured",
                        self.config.model,
                        vector.len(),
                        self.config.dim
                    )));
                }
                if vector.iter().any(|value| !value.is_finite()) {
                    return Err(EmbedError::Backend(
                        "provider returned a non-finite embedding".into(),
                    ));
                }
                Ok(vector)
            })
            .collect()
    }

    fn embed_batch(&self, batch: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        let url = self.url();
        let body = self.request_body(batch);
        let mut request = ureq::post(&url).header("content-type", "application/json");
        if let Some(key) = &self.config.api_key {
            if self.config.kind == ProviderKind::Gemini {
                request = request.header("x-goog-api-key", key);
            } else {
                request = request.header("authorization", &format!("Bearer {key}"));
            }
        }
        let mut response = request
            .send_json(body)
            .map_err(|error| EmbedError::Backend(format!("{error}")))?;
        let status = response.status().as_u16();
        let text = response
            .body_mut()
            .read_to_string()
            .map_err(|error| EmbedError::Backend(format!("{error}")))?;
        if !(200..300).contains(&status) {
            return Err(EmbedError::Backend(format!(
                "{} embeddings endpoint returned {status}: {}",
                self.config.kind.as_str(),
                &text[..text.len().min(300)]
            )));
        }
        let value: Value =
            serde_json::from_str(&text).map_err(|error| EmbedError::Backend(format!("{error}")))?;
        self.parse_response(&value, batch.len())
    }
}

impl EmbeddingProvider for RestEmbedder {
    fn model_name(&self) -> &str {
        &self.config.model
    }

    fn dim(&self) -> usize {
        self.config.dim
    }

    fn embed(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(inputs.len());
        let batch_size = self.config.batch_size.max(1);
        for batch in inputs.chunks(batch_size) {
            out.extend(self.embed_batch(batch)?);
        }
        Ok(out)
    }
}

/// Selects the Hugging Face base URL without mutating the environment.
///
/// `KIVARA_HF_ENDPOINT` takes precedence over `HF_ENDPOINT`; the public Hub
/// is the final fallback. Trailing slashes are trimmed.
#[must_use]
pub fn select_hf_endpoint(kivara: Option<&str>, hf: Option<&str>) -> String {
    kivara
        .map(str::trim)
        .filter(|url| !url.is_empty())
        .or_else(|| hf.map(str::trim).filter(|url| !url.is_empty()))
        .unwrap_or("https://huggingface.co")
        .trim_end_matches('/')
        .to_string()
}

/// Hugging Face model downloader honoring `KIVARA_HF_ENDPOINT` / `HF_ENDPOINT`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfMirror {
    endpoint: String,
}

impl HfMirror {
    /// Creates a mirror client for an explicit base URL.
    ///
    /// # Errors
    /// Fails when the endpoint is empty or is not an `http(s)` URL.
    pub fn new(endpoint: impl Into<String>) -> Result<Self, EmbedError> {
        let endpoint = endpoint.into();
        let trimmed = endpoint.trim();
        if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
            return Err(EmbedError::InvalidConfig(format!(
                "Hugging Face endpoint must be an http(s) URL, got: {trimmed}"
            )));
        }
        Ok(Self {
            endpoint: trimmed.trim_end_matches('/').to_string(),
        })
    }

    /// Builds a client from `KIVARA_HF_ENDPOINT` then `HF_ENDPOINT`.
    #[must_use]
    pub fn from_env() -> Self {
        let endpoint = select_hf_endpoint(
            std::env::var("KIVARA_HF_ENDPOINT").ok().as_deref(),
            std::env::var("HF_ENDPOINT").ok().as_deref(),
        );
        match Self::new(endpoint) {
            Ok(mirror) => mirror,
            Err(_) => Self {
                endpoint: "https://huggingface.co".to_string(),
            },
        }
    }

    /// Configured base URL.
    #[must_use]
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// URL of one model file on this mirror.
    ///
    /// # Errors
    /// Fails on an unsafe file name (path traversal) or empty model id.
    pub fn resolve_url(&self, model_id: &str, filename: &str) -> Result<String, EmbedError> {
        validate_model_id(model_id)?;
        validate_filename(filename)?;
        Ok(format!(
            "{}/{}/resolve/main/{}",
            self.endpoint, model_id, filename
        ))
    }

    /// Downloads model files into `target_dir` and returns their local paths.
    /// Existing files are verified by length and re-fetched when empty.
    ///
    /// # Errors
    /// Fails on unsafe names, HTTP errors, oversized files or I/O failures.
    pub fn fetch_files(
        &self,
        model_id: &str,
        filenames: &[&str],
        target_dir: &Path,
    ) -> Result<Vec<PathBuf>, EmbedError> {
        std::fs::create_dir_all(target_dir)
            .map_err(|error| EmbedError::Backend(format!("create model dir: {error}")))?;
        let mut paths = Vec::with_capacity(filenames.len());
        for filename in filenames {
            let url = self.resolve_url(model_id, filename)?;
            let path = target_dir.join(filename);
            if std::fs::metadata(&path).is_ok_and(|meta| meta.len() > 0) {
                paths.push(path);
                continue;
            }
            let mut response = ureq::get(&url)
                .call()
                .map_err(|error| EmbedError::Backend(format!("GET {url}: {error}")))?;
            let bytes = response
                .body_mut()
                .with_config()
                .limit(MAX_MODEL_FILE_BYTES + 1)
                .read_to_vec()
                .map_err(|error| EmbedError::Backend(format!("read {url}: {error}")))?;
            if bytes.len() as u64 > MAX_MODEL_FILE_BYTES {
                return Err(EmbedError::Backend(format!(
                    "model file {filename} exceeds {} bytes",
                    MAX_MODEL_FILE_BYTES
                )));
            }
            std::fs::write(&path, &bytes).map_err(|error| {
                EmbedError::Backend(format!("write {}: {error}", path.display()))
            })?;
            paths.push(path);
        }
        Ok(paths)
    }
}

fn validate_model_id(model_id: &str) -> Result<(), EmbedError> {
    if model_id.trim().is_empty() || model_id.contains("..") || model_id.starts_with('/') {
        return Err(EmbedError::InvalidConfig(format!(
            "invalid model id: {model_id}"
        )));
    }
    Ok(())
}

fn validate_filename(filename: &str) -> Result<(), EmbedError> {
    let valid = !filename.is_empty()
        && !filename.contains('/')
        && !filename.contains('\\')
        && !filename.contains("..")
        && filename
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'));
    if !valid {
        return Err(EmbedError::InvalidConfig(format!(
            "invalid model file name: {filename}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Capture {
        path: Arc<std::sync::Mutex<String>>,
        headers: Arc<std::sync::Mutex<String>>,
        requests: Arc<AtomicUsize>,
    }

    /// Mock provider endpoint. Records method/path/headers/body and returns
    /// `response` for the first `serve` requests.
    fn mock_endpoint(response: &'static str, serve: usize) -> (u16, Capture) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind mock endpoint");
        let port = listener.local_addr().expect("mock addr").port();
        let path = Arc::new(std::sync::Mutex::new(String::new()));
        let headers = Arc::new(std::sync::Mutex::new(String::new()));
        let requests = Arc::new(AtomicUsize::new(0));
        let capture = Capture {
            path: Arc::clone(&path),
            headers: Arc::clone(&headers),
            requests: Arc::clone(&requests),
        };
        let server = tiny_http::Server::from_listener(listener, None).expect("mock server");
        std::thread::spawn(move || {
            for _ in 0..serve {
                let Ok(mut request) = server.recv() else {
                    break;
                };
                *path.lock().expect("path lock") = request.url().to_string();
                let mut header_text = String::new();
                for header in request.headers() {
                    header_text.push_str(&format!(
                        "{}:{}\n",
                        header.field.as_str().as_str(),
                        header.value.as_str()
                    ));
                }
                let mut body = String::new();
                let _ = request.as_reader().read_to_string(&mut body);
                header_text.push_str(&format!("BODY:{body}"));
                *headers.lock().expect("header lock") = header_text;
                requests.fetch_add(1, Ordering::SeqCst);
                let input_count = serde_json::from_str::<Value>(&body)
                    .ok()
                    .and_then(|value| {
                        value
                            .get("input")
                            .or_else(|| value.get("texts"))
                            .or_else(|| value.get("requests"))
                            .and_then(Value::as_array)
                            .map(Vec::len)
                    })
                    .unwrap_or(1);
                let generated = match response {
                    "AUTO_OPENAI" => {
                        let data: Vec<Value> = (0..input_count)
                            .map(|index| json!({ "embedding": [0.25 + index as f64 * 0.01, 0.5] }))
                            .collect();
                        json!({ "data": data }).to_string()
                    }
                    "AUTO_COHERE" => {
                        let vectors: Vec<Value> = (0..input_count)
                            .map(|index| json!([0.4 + index as f64 * 0.01, 0.6]))
                            .collect();
                        json!({ "id": "mock", "embeddings": { "float": vectors } }).to_string()
                    }
                    "AUTO_GEMINI" => {
                        let embeddings: Vec<Value> = (0..input_count)
                            .map(|index| json!({ "values": [0.1 + index as f64 * 0.01, 0.2] }))
                            .collect();
                        json!({ "embeddings": embeddings }).to_string()
                    }
                    _ => response.to_string(),
                };
                let mut reply = tiny_http::Response::from_string(generated);
                if let Ok(header) = tiny_http::Header::from_bytes(
                    b"Content-Type".as_ref(),
                    b"application/json".as_ref(),
                ) {
                    reply = reply.with_header(header);
                }
                let _ = request.respond(reply);
            }
        });
        (port, capture)
    }

    fn config(kind: ProviderKind, port: u16, dim: usize) -> ProviderConfig {
        ProviderConfig {
            kind,
            endpoint: format!("http://127.0.0.1:{port}"),
            model: kind.default_model().to_string(),
            api_key: Some(format!("{}-test-key", kind.as_str())),
            dim,
            batch_size: 2,
        }
    }

    #[test]
    fn provider_kind_parses_all_matrix_entries() {
        for (name, expected) in [
            ("onnx", ProviderKind::Onnx),
            ("hashing", ProviderKind::Hashing),
            ("openai", ProviderKind::OpenAI),
            ("gemini", ProviderKind::Gemini),
            ("voyage", ProviderKind::Voyage),
            ("cohere", ProviderKind::Cohere),
            ("jina", ProviderKind::Jina),
            ("ollama", ProviderKind::Ollama),
        ] {
            assert_eq!(ProviderKind::parse(name), Some(expected));
            assert_eq!(expected.as_str(), name);
            assert!(ProviderKind::parse(&name.to_ascii_uppercase()).is_some());
        }
        assert_eq!(ProviderKind::parse("unknown"), None);
    }

    #[test]
    fn openai_voyage_jina_and_ollama_use_compatible_protocol() {
        for kind in [
            ProviderKind::OpenAI,
            ProviderKind::Voyage,
            ProviderKind::Jina,
            ProviderKind::Ollama,
        ] {
            let (port, capture) = mock_endpoint("AUTO_OPENAI", 4);
            let embedder = RestEmbedder::new(config(kind, port, 2)).expect("build embedder");
            let vectors = embedder.embed(&["one", "two", "three"]).expect("embed");
            assert_eq!(vectors.len(), 3);
            assert_eq!(capture.requests.load(Ordering::SeqCst), 2);
            assert_eq!(capture.path.lock().expect("path").as_str(), "/embeddings");
            let headers = capture.headers.lock().expect("headers").clone();
            assert!(headers.to_ascii_lowercase().contains("bearer"));
            assert!(headers.contains("\"input\""));
        }
    }

    #[test]
    fn gemini_adapter_uses_batch_endpoint_and_api_key_header() {
        let (port, capture) = mock_endpoint("AUTO_GEMINI", 2);
        let mut settings = config(ProviderKind::Gemini, port, 2);
        settings.model = "gemini-embedding-001".to_string();
        let embedder = RestEmbedder::new(settings).expect("build gemini");
        let vectors = embedder.embed(&["first", "second"]).expect("embed");
        assert_eq!(vectors.len(), 2);
        assert_eq!(vectors[0], vec![0.1, 0.2]);
        assert_eq!(
            capture.path.lock().expect("path").as_str(),
            "/models/gemini-embedding-001:batchEmbedContents"
        );
        let headers = capture.headers.lock().expect("headers").clone();
        assert!(
            headers
                .to_ascii_lowercase()
                .contains("x-goog-api-key:gemini-test-key")
        );
        assert!(headers.contains("\"requests\""));
        assert!(headers.contains("\"parts\""));
    }

    #[test]
    fn cohere_adapter_reads_float_vectors() {
        let (port, capture) = mock_endpoint("AUTO_COHERE", 2);
        let embedder =
            RestEmbedder::new(config(ProviderKind::Cohere, port, 2)).expect("build cohere");
        let vectors = embedder.embed(&["alpha", "beta"]).expect("embed");
        assert_eq!(vectors.len(), 2);
        assert!((vectors[1][0] - 0.41).abs() < 1e-6, "{vectors:?}");
        assert!(vectors.iter().all(|vector| vector.len() == 2));
        assert_eq!(capture.path.lock().expect("path").as_str(), "/embed");
        let headers = capture.headers.lock().expect("headers").clone();
        let compact: String = headers.chars().filter(|ch| !ch.is_whitespace()).collect();
        assert!(
            compact.contains("\"input_type\":\"search_document\""),
            "body capture: {compact}"
        );
        assert!(compact.contains("\"embedding_types\":[\"float\"]"));
    }

    #[test]
    fn http_errors_and_dimension_mismatches_are_typed() {
        let (port, _) = mock_endpoint(r#"{"error":"rate limited"}"#, 2);
        let bad_status = RestEmbedder::new(config(ProviderKind::Jina, port, 2))
            .expect("build")
            .embed(&["x"]);
        assert!(matches!(bad_status, Err(EmbedError::Backend(_))));
        let (port, _) = mock_endpoint(r#"{"data":[{"embedding":[1.0,2.0,3.0]}]}"#, 2);
        let mismatch = RestEmbedder::new(config(ProviderKind::Voyage, port, 2))
            .expect("build")
            .embed(&["x"]);
        assert!(format!("{mismatch:?}").contains("dimension"));
    }

    #[test]
    fn provider_config_build_rejects_local_kinds() {
        let config = ProviderConfig::from_env(ProviderKind::Onnx);
        assert!(matches!(
            config.clone().build(),
            Err(EmbedError::InvalidConfig(_))
        ));
        assert!(config.endpoint.is_empty());
        assert_eq!(config.model, "local");
    }

    #[test]
    fn hf_endpoint_precedence_and_url_validation() {
        assert_eq!(
            select_hf_endpoint(Some(" https://mirror.cn/ "), Some("https://hub.org")),
            "https://mirror.cn"
        );
        assert_eq!(
            select_hf_endpoint(None, Some("https://hub.org/")),
            "https://hub.org"
        );
        assert_eq!(select_hf_endpoint(None, None), "https://huggingface.co");
        let mirror = HfMirror::new("https://hf-mirror.com").expect("mirror");
        assert_eq!(
            mirror
                .resolve_url("BAAI/bge-small-en-v1.5", "model.onnx")
                .expect("url"),
            "https://hf-mirror.com/BAAI/bge-small-en-v1.5/resolve/main/model.onnx"
        );
        assert!(mirror.resolve_url("../evil", "model.onnx").is_err());
        assert!(mirror.resolve_url("org/model", "../model.onnx").is_err());
        assert!(HfMirror::new("ftp://bad").is_err());
    }

    #[test]
    fn hf_mirror_fetch_files_to_disk() {
        // One shared server serves the model file on the mirror path.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let server = tiny_http::Server::from_listener(listener, None).expect("server");
        std::thread::spawn(move || {
            for _ in 0..4 {
                let Ok(request) = server.recv() else { break };
                let body = if request.url().ends_with("/resolve/main/model.onnx") {
                    "onnx-bytes"
                } else {
                    "tokenizer-bytes"
                };
                let _ = request.respond(tiny_http::Response::from_string(body));
            }
        });
        let dir = tempfile::tempdir().expect("temp dir");
        let mirror = HfMirror::new(format!("http://127.0.0.1:{port}")).expect("mirror");
        let paths = mirror
            .fetch_files("org/model", &["model.onnx", "tokenizer.json"], dir.path())
            .expect("download");
        assert_eq!(paths.len(), 2);
        assert_eq!(std::fs::read(&paths[0]).expect("read model"), b"onnx-bytes");
        assert_eq!(
            std::fs::read(&paths[1]).expect("read tokenizer"),
            b"tokenizer-bytes"
        );
        // Cached files are reused without another HTTP request.
        let again = mirror
            .fetch_files("org/model", &["model.onnx"], dir.path())
            .expect("cached");
        assert_eq!(again.len(), 1);
    }
}
