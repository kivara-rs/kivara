//! Cloud & self-hosted embedding providers speaking the OpenAI-compatible
//! `/v1/embeddings` protocol.
//!
//! Works with OpenAI (`text-embedding-3-small`), Ollama
//! (`http://localhost:11434/v1`), and any compatible endpoint. Inputs are
//! batched, dimensions are tracked and verified against the configured
//! model dimension, and HTTP errors surface as [`EmbedError::Backend`].
//!
//! Enabled by the `remote` cargo feature (uses `ureq`, pure Rust).

use serde_json::json;

use crate::{EmbedError, EmbeddingProvider};

/// Default remote batch size (inputs per HTTP request).
pub const REMOTE_BATCH_SIZE: usize = 32;

/// Embedding provider for OpenAI-compatible `/embeddings` endpoints.
#[derive(Debug, Clone)]
pub struct OpenAICompatibleEmbedder {
    endpoint: String,
    model: String,
    api_key: Option<String>,
    dim: usize,
    batch_size: usize,
}

impl OpenAICompatibleEmbedder {
    /// Creates an embedder for `model` at `endpoint` (base URL including
    /// `/v1`, e.g. `https://api.openai.com/v1` or
    /// `http://localhost:11434/v1` for Ollama).
    ///
    /// `dim` is the model's output dimension (e.g. 1536 for
    /// `text-embedding-3-small`); every response is verified against it.
    ///
    /// # Errors
    /// Fails on empty endpoint/model or a zero dimension.
    pub fn new(
        endpoint: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
        dim: usize,
    ) -> Result<Self, EmbedError> {
        let endpoint = endpoint.into();
        let model = model.into();
        if endpoint.trim().is_empty() {
            return Err(EmbedError::InvalidConfig(
                "endpoint must not be empty".into(),
            ));
        }
        if model.trim().is_empty() {
            return Err(EmbedError::InvalidConfig("model must not be empty".into()));
        }
        if dim == 0 {
            return Err(EmbedError::InvalidConfig(
                "dim must be greater than zero".into(),
            ));
        }
        Ok(Self {
            endpoint,
            model,
            api_key,
            dim,
            batch_size: REMOTE_BATCH_SIZE,
        })
    }

    /// Overrides the batch size (inputs per HTTP request).
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    /// Embeds one batch, returning exactly one vector per input.
    fn embed_batch(&self, batch: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        let url = format!("{}/embeddings", self.endpoint.trim_end_matches('/'));
        let body = json!({ "model": self.model, "input": batch });
        let mut request = ureq::post(&url).header("content-type", "application/json");
        if let Some(key) = &self.api_key {
            request = request.header("authorization", &format!("Bearer {key}"));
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
                "embeddings endpoint returned {status}: {}",
                &text[..text.len().min(300)]
            )));
        }
        let value: serde_json::Value =
            serde_json::from_str(&text).map_err(|error| EmbedError::Backend(format!("{error}")))?;

        let data = value
            .get("data")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| EmbedError::Backend("response is missing the data array".into()))?;
        let mut indexed: Vec<(usize, Vec<f32>)> = data
            .iter()
            .map(|item| {
                let index = item
                    .get("index")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0) as usize;
                let vector = item
                    .get("embedding")
                    .and_then(serde_json::Value::as_array)
                    .map(|values| {
                        values
                            .iter()
                            .filter_map(serde_json::Value::as_f64)
                            .map(|value| value as f32)
                            .collect::<Vec<_>>()
                    })
                    .ok_or_else(|| {
                        EmbedError::Backend("response item is missing an embedding".into())
                    })?;
                Ok((index, vector))
            })
            .collect::<Result<Vec<_>, EmbedError>>()?;
        indexed.sort_by_key(|(index, _)| *index);
        if indexed.len() != batch.len() {
            return Err(EmbedError::Backend(format!(
                "embeddings endpoint returned {} vectors for {} inputs",
                indexed.len(),
                batch.len()
            )));
        }
        let vectors: Vec<Vec<f32>> = indexed.into_iter().map(|(_, vector)| vector).collect();
        for vector in &vectors {
            if vector.len() != self.dim {
                return Err(EmbedError::Backend(format!(
                    "model {} returned dimension {} but {} was configured",
                    self.model,
                    vector.len(),
                    self.dim
                )));
            }
        }
        Ok(vectors)
    }
}

impl EmbeddingProvider for OpenAICompatibleEmbedder {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(inputs.len());
        for batch in inputs.chunks(self.batch_size) {
            out.extend(self.embed_batch(batch)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn expect_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(err) => panic!("expected success, got: {err:?}"),
        }
    }

    /// Spawns an OpenAI-compatible mock server; returns (port, request count).
    fn mock_server(status: u16, dim: usize, echo_index: bool) -> (u16, Arc<AtomicUsize>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let requests = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&requests);
        std::thread::spawn(move || {
            let server = tiny_http::Server::from_listener(listener, None).expect("server");
            // Serve up to 64 requests; the test process exits afterwards.
            for _ in 0..64 {
                let Ok(mut request) = server.recv() else {
                    break;
                };
                counter.fetch_add(1, Ordering::SeqCst);
                let mut body_text = String::new();
                let _ = request.as_reader().read_to_string(&mut body_text);
                let input_count = serde_json::from_str::<serde_json::Value>(&body_text)
                    .ok()
                    .and_then(|value| {
                        value
                            .get("input")
                            .and_then(serde_json::Value::as_array)
                            .map(|inputs| inputs.len())
                    })
                    .unwrap_or(1);
                let body = if status == 200 {
                    let mut items = String::new();
                    for index in 0..input_count {
                        let vector: Vec<String> = (0..dim)
                            .map(|d| format!("{}", (d + index) as f64))
                            .collect();
                        let index_field = if echo_index {
                            format!(r#""index":{index},"#)
                        } else {
                            String::new()
                        };
                        items.push_str(&format!(
                            "{{{index_field}\"embedding\":[{}]}}",
                            vector.join(",")
                        ));
                        if index + 1 < input_count {
                            items.push(',');
                        }
                    }
                    format!(r#"{{"data":[{items}]}}"#)
                } else {
                    format!(r#"{{"error":{{"message":"mock failure {status}"}}}}"#)
                };
                let mut response = tiny_http::Response::from_string(body).with_status_code(status);
                if let Ok(header) = tiny_http::Header::from_bytes(
                    b"Content-Type".as_ref(),
                    b"application/json".as_ref(),
                ) {
                    response = response.with_header(header);
                }
                let _ = request.respond(response);
            }
        });
        (port, requests)
    }

    #[test]
    fn batches_inputs_and_tracks_dimension() {
        let (port, requests) = mock_server(200, 4, true);
        let embedder = expect_ok(OpenAICompatibleEmbedder::new(
            format!("http://127.0.0.1:{port}/v1"),
            "test-model",
            None,
            4,
        ))
        .with_batch_size(2);
        let vectors = expect_ok(embedder.embed(&["one", "two", "three"]));
        assert_eq!(vectors.len(), 3, "one vector per input");
        assert!(
            vectors.iter().all(|vector| vector.len() == 4),
            "dimension tracked against the configured dim"
        );
        // 3 inputs with batch size 2 → exactly 2 HTTP requests.
        assert_eq!(requests.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn empty_input_makes_no_request() {
        let (port, requests) = mock_server(200, 4, false);
        let embedder = expect_ok(OpenAICompatibleEmbedder::new(
            format!("http://127.0.0.1:{port}/v1"),
            "m",
            None,
            4,
        ))
        .with_batch_size(2);
        assert!(expect_ok(embedder.embed(&[])).is_empty());
        assert_eq!(requests.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn http_errors_surface_as_backend_errors() {
        let (port, _) = mock_server(500, 4, false);
        let embedder = expect_ok(OpenAICompatibleEmbedder::new(
            format!("http://127.0.0.1:{port}/v1"),
            "m",
            None,
            4,
        ))
        .with_batch_size(2);
        let error = embedder.embed(&["input"]).expect_err("must fail");
        assert!(matches!(error, EmbedError::Backend(_)));
        assert!(format!("{error}").contains("500"));
    }

    #[test]
    fn dimension_mismatch_is_rejected() {
        let (port, _) = mock_server(200, 3, false);
        let embedder = expect_ok(OpenAICompatibleEmbedder::new(
            format!("http://127.0.0.1:{port}/v1"),
            "m",
            None,
            4,
        ))
        .with_batch_size(2);
        let error = embedder.embed(&["input"]).expect_err("dim mismatch");
        assert!(format!("{error}").contains("dimension"));
    }

    #[test]
    fn constructor_validates_inputs() {
        assert!(OpenAICompatibleEmbedder::new("", "m", None, 4).is_err());
        assert!(OpenAICompatibleEmbedder::new("http://x", " ", None, 4).is_err());
        assert!(OpenAICompatibleEmbedder::new("http://x", "m", None, 0).is_err());
    }

    #[test]
    fn send_and_sync() {
        fn assert_traits<T: Send + Sync>() {}
        assert_traits::<OpenAICompatibleEmbedder>();
        assert_traits::<Box<dyn EmbeddingProvider>>();
    }
}
