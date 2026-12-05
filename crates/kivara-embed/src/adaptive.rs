//! Adaptive embedding fallback and offline API cost estimation.
//!
//! [`AdaptiveFallbackEmbedder`] wraps a primary (typically remote) provider
//! and a local fallback. Any failure or timeout on the primary is recorded in
//! an in-memory, thread-safe event log and transparently retried on the
//! fallback, so ingestion never stalls because a cloud endpoint is down.
//!
//! [`estimate_ingest_cost`] is a pure function: it counts tokens with a
//! deterministic heuristic and computes the estimated USD cost before any
//! remote call is made. No network, no telemetry, no `unsafe`.

use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

use parking_lot::Mutex;

use crate::{EmbedError, EmbeddingProvider};

/// One recorded primary→fallback transition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FallbackEvent {
    /// Monotonic sequence number (1-based) for deterministic observability.
    pub sequence: u64,
    /// Why the primary was abandoned (`error: …` or `timeout: …`).
    pub reason: String,
    /// Model id of the failed primary.
    pub primary_model: String,
    /// Model id of the fallback that served the batch.
    pub fallback_model: String,
    /// Number of inputs in the affected batch.
    pub batch_size: usize,
}

/// An embedder that automatically falls back to a local provider when the
/// primary fails or exceeds a configured timeout.
///
/// Both providers must expose the same dimensionality; this is validated at
/// construction time so a fallback can never write vectors of the wrong size
/// into the bundle. `model_name()` reports the **primary** model so cached and
/// persisted vectors keep a stable identity.
pub struct AdaptiveFallbackEmbedder {
    primary: Arc<dyn EmbeddingProvider>,
    fallback: Arc<dyn EmbeddingProvider>,
    timeout: Option<Duration>,
    events: Mutex<Vec<FallbackEvent>>,
}

impl AdaptiveFallbackEmbedder {
    /// Creates an adaptive embedder from a primary and a local fallback.
    ///
    /// # Errors
    /// Fails with [`EmbedError::InvalidConfig`] when the two providers have
    /// different vector dimensions.
    pub fn new(
        primary: Arc<dyn EmbeddingProvider>,
        fallback: Arc<dyn EmbeddingProvider>,
    ) -> Result<Self, EmbedError> {
        if primary.dim() != fallback.dim() {
            return Err(EmbedError::InvalidConfig(format!(
                "fallback dimension {} does not match primary dimension {}",
                fallback.dim(),
                primary.dim()
            )));
        }
        Ok(Self {
            primary,
            fallback,
            timeout: None,
            events: Mutex::new(Vec::new()),
        })
    }

    /// Enables a wall-clock timeout for primary calls. On timeout the primary
    /// thread is detached (it cannot be forcibly stopped) and the batch is
    /// served by the fallback.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Snapshot of all recorded fallback events, oldest first.
    #[must_use]
    pub fn fallback_events(&self) -> Vec<FallbackEvent> {
        self.events.lock().clone()
    }

    /// Number of recorded fallback events.
    #[must_use]
    pub fn fallback_count(&self) -> usize {
        self.events.lock().len()
    }

    /// Model id of the configured fallback (for observability UIs).
    #[must_use]
    pub fn fallback_model(&self) -> &str {
        self.fallback.model_name()
    }

    fn record(&self, reason: String, batch_size: usize) {
        let mut events = self.events.lock();
        let sequence = events.len() as u64 + 1;
        events.push(FallbackEvent {
            sequence,
            reason,
            primary_model: self.primary.model_name().to_string(),
            fallback_model: self.fallback.model_name().to_string(),
            batch_size,
        });
    }

    /// Runs the primary, optionally under a timeout, returning its error.
    fn try_primary(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        match self.timeout {
            None => self.primary.embed(inputs),
            Some(timeout) => {
                let owned: Vec<String> = inputs.iter().map(|text| (*text).to_string()).collect();
                let provider = Arc::clone(&self.primary);
                let (tx, rx) = mpsc::channel();
                std::thread::spawn(move || {
                    let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
                    let result = provider.embed(&refs);
                    // A closed receiver simply means the caller timed out.
                    let _ = tx.send(result);
                });
                match rx.recv_timeout(timeout) {
                    Ok(result) => result,
                    Err(error) => Err(EmbedError::Backend(format!(
                        "primary timed out after {}ms ({error})",
                        timeout.as_millis()
                    ))),
                }
            }
        }
    }
}

impl EmbeddingProvider for AdaptiveFallbackEmbedder {
    fn model_name(&self) -> &str {
        self.primary.model_name()
    }

    fn dim(&self) -> usize {
        self.primary.dim()
    }

    fn fallback_count(&self) -> usize {
        self.events.lock().len()
    }

    fn embed(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        match self.try_primary(inputs) {
            Ok(vectors) => Ok(vectors),
            Err(primary_error) => {
                self.record(format!("error: {primary_error}"), inputs.len());
                self.fallback.embed(inputs).map_err(|fallback_error| {
                    EmbedError::Backend(format!(
                        "primary failed ({primary_error}) and fallback failed ({fallback_error})"
                    ))
                })
            }
        }
    }
}

/// Builds an [`AdaptiveFallbackEmbedder`] directly from a unified provider
/// name. Configuration (endpoint/model/key/dim) comes from the provider's
/// environment variables; failures fall back to `fallback` and are logged.
///
/// # Errors
/// Fails when the provider is local-only, misconfigured, or dimensionally
/// incompatible with the fallback.
#[cfg(feature = "remote")]
pub fn adaptive_from_provider(
    kind: crate::providers::ProviderKind,
    fallback: Arc<dyn EmbeddingProvider>,
) -> Result<AdaptiveFallbackEmbedder, EmbedError> {
    let primary = crate::providers::ProviderConfig::from_env(kind).build()?;
    let mut adaptive = AdaptiveFallbackEmbedder::new(primary, fallback)?;
    if let Some(timeout) = std::env::var("KIVARA_REMOTE_TIMEOUT_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .map(Duration::from_millis)
    {
        adaptive = adaptive.with_timeout(timeout);
    }
    Ok(adaptive)
}

/// Default USD price per million tokens for well-known embedding models.
///
/// Unknown models use a conservative general-purpose rate; local providers
/// are free. The CLI's cost subcommand uses this for every matrix provider.
#[must_use]
pub fn default_price_per_million(model: &str) -> f64 {
    match model {
        "text-embedding-3-small" | "text-embedding-ada-002" => 0.02,
        "text-embedding-3-large" => 0.13,
        "gemini-embedding-001" | "text-embedding-004" => 0.0,
        "voyage-3.5" | "voyage-3-large" | "voyage-law-2" => 0.06,
        "embed-english-v3.0" | "embed-multilingual-v3.0" => 0.10,
        "jina-embeddings-v3" | "jina-embeddings-v2-base-en" => 0.02,
        "nomic-embed-text" | "local" | "kivara-hashing-v1" => 0.0,
        _ => 0.02,
    }
}

/// Provider-aware pre-flight cost estimate.
///
/// Uses the provider's default model, dimension and batch size unless the
/// environment overrides them, so `--provider gemini --estimate` and the
/// estimator always agree.
#[cfg(feature = "remote")]
#[must_use]
pub fn estimate_provider_ingest_cost(
    kind: crate::providers::ProviderKind,
    texts: &[&str],
) -> IngestCostEstimate {
    let config = crate::providers::ProviderConfig::from_env(kind);
    estimate_ingest_cost(texts, &config.model, 0.0, config.batch_size)
}

/// Deterministic token estimate for one text.
///
/// Uses `max(word_count, ceil(chars / 4))`, a conservative approximation that
/// works for both space-delimited and CJK-heavy input without a tokenizer.
#[must_use]
pub fn estimate_tokens(text: &str) -> u64 {
    let chars = text.chars().count() as u64;
    let words = text.split_whitespace().count() as u64;
    let by_chars = chars.div_ceil(4);
    words.max(by_chars)
}

/// Pre-flight cost estimate for a remote ingestion.
#[derive(Debug, Clone, PartialEq)]
pub struct IngestCostEstimate {
    /// Number of texts/chunks to embed.
    pub chunks: usize,
    /// Total characters across all inputs.
    pub total_chars: usize,
    /// Deterministic token estimate.
    pub estimated_tokens: u64,
    /// Model the estimate applies to.
    pub model: String,
    /// USD per million tokens used for the calculation.
    pub price_per_million_tokens: f64,
    /// Estimated USD cost (`tokens / 1e6 * price`).
    pub estimated_cost_usd: f64,
    /// Number of API requests needed at the given batch size.
    pub requests: usize,
}

/// Computes the estimated token count and API cost before remote embedding.
///
/// `price_per_million_tokens <= 0` selects [`default_price_per_million`] for
/// `model`. `batch_size == 0` uses a single batch.
#[must_use]
pub fn estimate_ingest_cost(
    texts: &[&str],
    model: &str,
    price_per_million_tokens: f64,
    batch_size: usize,
) -> IngestCostEstimate {
    let total_chars: usize = texts.iter().map(|text| text.chars().count()).sum();
    let estimated_tokens: u64 = texts.iter().map(|text| estimate_tokens(text)).sum();
    let price = if price_per_million_tokens > 0.0 {
        price_per_million_tokens
    } else {
        default_price_per_million(model)
    };
    let batch = batch_size.max(1);
    IngestCostEstimate {
        chunks: texts.len(),
        total_chars,
        estimated_tokens,
        model: model.to_string(),
        price_per_million_tokens: price,
        estimated_cost_usd: estimated_tokens as f64 / 1_000_000.0 * price,
        requests: texts.len().div_ceil(batch),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ConstantProvider {
        name: &'static str,
        dim: usize,
        fail: bool,
        delay: Duration,
    }

    impl EmbeddingProvider for ConstantProvider {
        fn model_name(&self) -> &str {
            self.name
        }
        fn dim(&self) -> usize {
            self.dim
        }
        fn embed(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
            if !self.delay.is_zero() {
                std::thread::sleep(self.delay);
            }
            if self.fail {
                return Err(EmbedError::Backend("endpoint unavailable".into()));
            }
            Ok(inputs.iter().map(|_| vec![0.5f32; self.dim]).collect())
        }
    }

    fn provider(name: &'static str, dim: usize, fail: bool) -> Arc<dyn EmbeddingProvider> {
        Arc::new(ConstantProvider {
            name,
            dim,
            fail,
            delay: Duration::ZERO,
        })
    }

    #[test]
    fn primary_success_does_not_record_a_fallback() {
        let adaptive = match AdaptiveFallbackEmbedder::new(
            provider("remote", 4, false),
            provider("local", 4, false),
        ) {
            Ok(adaptive) => adaptive,
            Err(error) => panic!("{error}"),
        };
        let vectors = match adaptive.embed(&["a", "b"]) {
            Ok(vectors) => vectors,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(vectors.len(), 2);
        assert_eq!(adaptive.model_name(), "remote");
        assert_eq!(adaptive.fallback_model(), "local");
        assert_eq!(adaptive.fallback_count(), 0);
    }

    #[test]
    fn primary_failure_falls_back_and_is_recorded() {
        let adaptive = match AdaptiveFallbackEmbedder::new(
            provider("remote", 4, true),
            provider("local-onnx", 4, false),
        ) {
            Ok(adaptive) => adaptive,
            Err(error) => panic!("{error}"),
        };
        let vectors = match adaptive.embed(&["only"]) {
            Ok(vectors) => vectors,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(vectors[0].len(), 4);
        let events = adaptive.fallback_events();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].sequence, 1);
        assert_eq!(events[0].primary_model, "remote");
        assert_eq!(events[0].fallback_model, "local-onnx");
        assert_eq!(events[0].batch_size, 1);
        assert!(events[0].reason.contains("endpoint unavailable"));
    }

    #[test]
    fn dimension_mismatch_is_rejected() {
        assert!(
            AdaptiveFallbackEmbedder::new(
                provider("remote", 8, false),
                provider("local", 4, false)
            )
            .is_err()
        );
    }

    #[test]
    fn both_providers_failing_surfaces_a_combined_error() {
        let adaptive = match AdaptiveFallbackEmbedder::new(
            provider("remote", 4, true),
            provider("local", 4, true),
        ) {
            Ok(adaptive) => adaptive,
            Err(error) => panic!("{error}"),
        };
        let error = match adaptive.embed(&["x"]) {
            Ok(_) => panic!("expected failure"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("fallback failed"));
        assert_eq!(adaptive.fallback_count(), 1);
    }

    #[test]
    fn timeout_falls_back_to_local() {
        let slow = Arc::new(ConstantProvider {
            name: "slow-remote",
            dim: 4,
            fail: false,
            delay: Duration::from_millis(250),
        });
        let adaptive = match AdaptiveFallbackEmbedder::new(slow, provider("local", 4, false)) {
            Ok(adaptive) => adaptive,
            Err(error) => panic!("{error}"),
        }
        .with_timeout(Duration::from_millis(10));
        let vectors = match adaptive.embed(&["hello"]) {
            Ok(vectors) => vectors,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(vectors.len(), 1);
        let events = adaptive.fallback_events();
        assert_eq!(events.len(), 1);
        assert!(events[0].reason.contains("timed out"));
    }

    #[test]
    fn cost_estimate_is_deterministic_and_scales() {
        let texts = ["hello world", "retrieval augmented generation"];
        let estimate = estimate_ingest_cost(&texts, "text-embedding-3-small", 0.0, 32);
        assert_eq!(estimate.chunks, 2);
        assert_eq!(estimate.model, "text-embedding-3-small");
        assert_eq!(estimate.price_per_million_tokens, 0.02);
        assert!(estimate.estimated_tokens > 0);
        assert_eq!(estimate.requests, 1);
        assert!(estimate.estimated_cost_usd > 0.0);
        let doubled = estimate_ingest_cost(&[texts[0], texts[1], texts[0], texts[1]], "m", 1.0, 2);
        assert_eq!(doubled.estimated_tokens, estimate.estimated_tokens * 2);
        assert_eq!(doubled.requests, 2);
    }

    #[test]
    fn empty_inputs_cost_nothing() {
        let estimate = estimate_ingest_cost(&[], "any-model", 0.0, 8);
        assert_eq!(estimate.estimated_tokens, 0);
        assert_eq!(estimate.estimated_cost_usd, 0.0);
        assert_eq!(estimate.requests, 0);
    }

    #[test]
    fn token_estimate_handles_cjk_and_empty() {
        assert_eq!(estimate_tokens(""), 0);
        assert!(estimate_tokens("中文检索增强") >= 2);
        assert!(estimate_tokens("one two three four") >= 4);
    }

    #[test]
    fn matrix_models_have_known_prices() {
        assert_eq!(default_price_per_million("gemini-embedding-001"), 0.0);
        assert_eq!(default_price_per_million("voyage-3.5"), 0.06);
        assert_eq!(default_price_per_million("embed-english-v3.0"), 0.10);
        assert_eq!(default_price_per_million("jina-embeddings-v3"), 0.02);
        assert_eq!(default_price_per_million("nomic-embed-text"), 0.0);
    }

    #[cfg(feature = "remote")]
    #[test]
    fn provider_cost_estimate_uses_provider_defaults() {
        let estimate = estimate_provider_ingest_cost(
            crate::providers::ProviderKind::Gemini,
            &["hello world", "retrieval augmented generation"],
        );
        assert_eq!(estimate.model, "gemini-embedding-001");
        assert_eq!(estimate.price_per_million_tokens, 0.0);
        assert_eq!(estimate.requests, 1);
        assert!(estimate.estimated_tokens > 0);
    }

    #[cfg(feature = "remote")]
    #[test]
    fn adaptive_builder_rejects_local_provider_kinds() {
        assert!(
            adaptive_from_provider(
                crate::providers::ProviderKind::Onnx,
                provider("local", 4, false),
            )
            .is_err()
        );
    }
}
