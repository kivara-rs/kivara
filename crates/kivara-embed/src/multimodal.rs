//! Unified multimodal embedding surface.
//!
//! A `.kiv` bundle can hold text, images, audio and video in one index. This
//! module defines the shared-space contract ([`MultimodalEmbedder`]) and a
//! deterministic offline implementation ([`HashingMultimodalEmbedder`]).
//!
//! **Scope (v0.1.x):** media assets are zlib-compressed blobs with header
//! probing, synthetic thumbnail PNGs and caller-supplied captions. The shared
//! space is a hashing feature map: caption/transcript tokens carry weight 1.0,
//! a modality marker 0.15 and four 4-byte BLAKE3 chunks of the raw bytes 0.35.
//! It is *not* a learned embedding — there is no local CLIP, SigLIP or Whisper
//! encoder, no pixel/frame decoding and no speech recognition. Retrieval is
//! therefore caption-dependent: an uncaptioned photograph does not match a
//! text query merely because of its visual content.
//!
//! [`TextProviderMultimodalEmbedder`] adapts an existing text
//! [`EmbeddingProvider`] (local ONNX via `FastEmbedProvider`, or an
//! OpenAI-compatible remote endpoint) for pure-text lanes. Its media vectors
//! still come from the hashing map so dimensions stay consistent. Real local
//! neural vision/audio encoders are planned for v0.2.0; no network, model
//! download or `unsafe` code is needed today.

use std::sync::Arc;

use crate::{EmbedError, EmbeddingProvider};

/// Default dimensionality of the shared text ↔ media space.
pub const DEFAULT_SHARED_DIM: usize = 256;

/// Which modality an input belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Modality {
    /// Plain text (queries or document chunks).
    Text,
    /// Raster image.
    Image,
    /// Audio recording or transcript.
    Audio,
    /// Video / video segment.
    Video,
}

impl Modality {
    /// Canonical lowercase name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
        }
    }

    /// Parses a canonical modality name.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "text" => Some(Self::Text),
            "image" | "img" => Some(Self::Image),
            "audio" | "sound" => Some(Self::Audio),
            "video" | "frame" => Some(Self::Video),
            _ => None,
        }
    }

    /// Whether this modality carries raw media bytes.
    #[must_use]
    pub fn is_media(self) -> bool {
        self != Self::Text
    }
}

/// One embedding input, spanning text and media in a single representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultimodalInput<'a> {
    /// Modality of this input.
    pub modality: Modality,
    /// Caption, transcript or plain query text.
    pub text: &'a str,
    /// Raw media bytes (empty for [`Modality::Text`]).
    pub bytes: &'a [u8],
}

impl<'a> MultimodalInput<'a> {
    /// A pure text input.
    #[must_use]
    pub fn text(value: &'a str) -> Self {
        Self {
            modality: Modality::Text,
            text: value,
            bytes: &[],
        }
    }

    /// A media input with its caption/transcript.
    #[must_use]
    pub fn media(modality: Modality, bytes: &'a [u8], caption: &'a str) -> Self {
        Self {
            modality,
            text: caption,
            bytes,
        }
    }
}

/// Contract for a shared text/image/audio/video vector space.
///
/// Implementations must be deterministic and thread-safe. Every returned
/// vector has exactly [`Self::dimension`] components, in input order.
pub trait MultimodalEmbedder: Send + Sync {
    /// Identifier persisted alongside media vectors.
    fn model_name(&self) -> &str;

    /// Dimensionality of the shared space.
    fn dimension(&self) -> usize;

    /// Embeds a batch of mixed-modality inputs.
    ///
    /// # Errors
    /// Fails when a backend cannot process the batch.
    fn embed_multimodal(&self, inputs: &[MultimodalInput<'_>])
    -> Result<Vec<Vec<f32>>, EmbedError>;

    /// Embeds plain text (queries). Defaults to delegating to the shared space.
    ///
    /// # Errors
    /// Fails when the backend cannot process the batch.
    fn embed_text(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        let inputs: Vec<MultimodalInput<'_>> = texts
            .iter()
            .map(|text| MultimodalInput::text(text))
            .collect();
        self.embed_multimodal(&inputs)
    }

    /// Embeds one media asset given its bytes and caption/transcript.
    ///
    /// # Errors
    /// Fails when the backend returns a malformed batch.
    fn embed_media(
        &self,
        modality: Modality,
        bytes: &[u8],
        caption: &str,
    ) -> Result<Vec<f32>, EmbedError> {
        let inputs = [MultimodalInput::media(modality, bytes, caption)];
        let mut vectors = self.embed_multimodal(&inputs)?;
        match vectors.pop() {
            Some(vector) if vectors.is_empty() => Ok(vector),
            _ => Err(EmbedError::Backend(
                "multimodal embedder returned a malformed batch".into(),
            )),
        }
    }
}

fn text_tokens(text: &str) -> Vec<String> {
    text.split(|ch: char| !ch.is_alphanumeric())
        .filter(|token| token.chars().count() >= 2)
        .map(str::to_lowercase)
        .collect()
}

fn feature_hash(weighted: &[(String, f32)], dim: usize) -> Vec<f32> {
    let mut vector = vec![0.0f32; dim];
    for (token, weight) in weighted {
        let digest = blake3::hash(token.as_bytes());
        let bytes = digest.as_bytes();
        let bucket = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize % dim;
        let sign = if bytes[4] & 1 == 0 { 1.0 } else { -1.0 };
        vector[bucket] += sign * weight;
    }
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 && norm.is_finite() {
        for value in &mut vector {
            *value /= norm;
        }
    }
    vector
}

/// Deterministic offline shared text ↔ media embedder.
///
/// Caption/transcript tokens carry weight `1.0`; a bounded content fingerprint
/// derived from the media bytes carries weight `0.35` so identical captions on
/// different bytes remain distinguishable without destroying cross-modal
/// alignment. The modality name is injected as a low-weight token so
/// `text → image` and `text → audio` can be told apart when needed.
#[derive(Debug, Clone)]
pub struct HashingMultimodalEmbedder {
    dim: usize,
}

impl Default for HashingMultimodalEmbedder {
    fn default() -> Self {
        Self {
            dim: DEFAULT_SHARED_DIM,
        }
    }
}

impl HashingMultimodalEmbedder {
    /// Creates an embedder with an explicit shared-space dimension.
    ///
    /// # Errors
    /// Fails when `dim == 0`.
    pub fn new(dim: usize) -> Result<Self, EmbedError> {
        if dim == 0 {
            return Err(EmbedError::InvalidConfig(
                "shared space dimension must be greater than zero".into(),
            ));
        }
        Ok(Self { dim })
    }

    /// Builds the weighted token list for one input. Exposed for tests and for
    /// adapters that need to inspect the shared-space features.
    #[must_use]
    pub fn features(input: &MultimodalInput<'_>) -> Vec<(String, f32)> {
        let mut weighted: Vec<(String, f32)> = text_tokens(input.text)
            .into_iter()
            .map(|token| (token, 1.0))
            .collect();
        weighted.push((format!("modality:{}", input.modality.as_str()), 0.15));
        if input.modality.is_media() && !input.bytes.is_empty() {
            let digest = blake3::hash(input.bytes);
            let bytes = digest.as_bytes();
            for (index, chunk) in bytes.chunks(4).take(4).enumerate() {
                if chunk.len() == 4 {
                    weighted.push((
                        format!(
                            "bytes:{index}:{:02x}{:02x}{:02x}{:02x}",
                            chunk[0], chunk[1], chunk[2], chunk[3]
                        ),
                        0.35,
                    ));
                }
            }
        }
        weighted
    }
}

impl MultimodalEmbedder for HashingMultimodalEmbedder {
    fn model_name(&self) -> &str {
        "kivara-multimodal-shared-v1"
    }

    fn dimension(&self) -> usize {
        self.dim
    }

    fn embed_multimodal(
        &self,
        inputs: &[MultimodalInput<'_>],
    ) -> Result<Vec<Vec<f32>>, EmbedError> {
        Ok(inputs
            .iter()
            .map(|input| feature_hash(&Self::features(input), self.dim))
            .collect())
    }
}

/// Adapts an existing text [`EmbeddingProvider`] (local ONNX or remote HTTP)
/// to the multimodal surface.
///
/// The provider is used for `embed_text_raw` / [`Self::text_provider`] on
/// pure-text lanes. The cross-modal space itself stays deterministic and
/// dimension-consistent via [`HashingMultimodalEmbedder`]: `text → image`
/// works through caption tokens and a content fingerprint, not a neural vision
/// model.
pub struct TextProviderMultimodalEmbedder {
    shared: HashingMultimodalEmbedder,
    provider: Arc<dyn EmbeddingProvider>,
    label: String,
}

impl TextProviderMultimodalEmbedder {
    /// Wraps a text provider in a shared multimodal space.
    pub fn new(provider: Arc<dyn EmbeddingProvider>) -> Self {
        let label = format!("{}-multimodal-shared", provider.model_name());
        Self {
            shared: HashingMultimodalEmbedder::default(),
            provider,
            label,
        }
    }

    /// The underlying text provider (ONNX / remote).
    #[must_use]
    pub fn text_provider(&self) -> &dyn EmbeddingProvider {
        self.provider.as_ref()
    }

    /// Embeds text with the real provider (text-only lane, not shared space).
    ///
    /// # Errors
    /// Fails when the provider cannot process the batch.
    pub fn embed_text_raw(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        self.provider.embed(texts)
    }
}

impl MultimodalEmbedder for TextProviderMultimodalEmbedder {
    fn model_name(&self) -> &str {
        &self.label
    }

    fn dimension(&self) -> usize {
        self.shared.dimension()
    }

    fn embed_multimodal(
        &self,
        inputs: &[MultimodalInput<'_>],
    ) -> Result<Vec<Vec<f32>>, EmbedError> {
        self.shared.embed_multimodal(inputs)
    }
}

/// Builds a remote OpenAI-compatible adapter.
///
/// # Errors
/// Fails on invalid endpoint/model/dimension.
#[cfg(feature = "remote")]
pub fn remote_multimodal_embedder(
    endpoint: impl Into<String>,
    model: impl Into<String>,
    api_key: Option<String>,
    dim: usize,
) -> Result<TextProviderMultimodalEmbedder, EmbedError> {
    let provider = crate::OpenAICompatibleEmbedder::new(endpoint, model, api_key, dim)?;
    Ok(TextProviderMultimodalEmbedder::new(Arc::new(provider)))
}

/// Cosine similarity between two shared-space vectors.
///
/// # Errors
/// Fails on empty or mismatched vectors.
pub fn cross_modal_similarity(a: &[f32], b: &[f32]) -> Result<f32, EmbedError> {
    if a.is_empty() || a.len() != b.len() {
        return Err(EmbedError::InvalidConfig(format!(
            "shared-space vectors must be non-empty and equal length ({} vs {})",
            a.len(),
            b.len()
        )));
    }
    let dot: f32 = a.iter().zip(b).map(|(left, right)| left * right).sum();
    let norm_a = a.iter().map(|value| value * value).sum::<f32>().sqrt();
    let norm_b = b.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return Ok(0.0);
    }
    Ok((dot / (norm_a * norm_b)).clamp(-1.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HashingEmbedder;

    #[test]
    fn text_to_image_matches_caption_in_shared_space() {
        let embedder = HashingMultimodalEmbedder::default();
        let image = embedder
            .embed_media(Modality::Image, b"png-bytes", "sunset over mountains")
            .expect("embed image");
        let matching = embedder
            .embed_text(&["sunset over mountains"])
            .expect("embed query")
            .remove(0);
        let unrelated = embedder
            .embed_text(&["database migration guide"])
            .expect("embed query")
            .remove(0);
        let good = cross_modal_similarity(&matching, &image).expect("score");
        let bad = cross_modal_similarity(&unrelated, &image).expect("score");
        assert!(good > bad, "expected {good} > {bad}");
        assert!(good > 0.5);
        assert_eq!(image.len(), DEFAULT_SHARED_DIM);
    }

    #[test]
    fn audio_transcript_supports_audio_to_text() {
        let embedder = HashingMultimodalEmbedder::default();
        let audio = embedder
            .embed_media(
                Modality::Audio,
                b"wav-bytes",
                "amharic interview about peace",
            )
            .expect("embed audio");
        let text = embedder
            .embed_text(&["amharic interview about peace"])
            .expect("embed text")
            .remove(0);
        assert!(cross_modal_similarity(&text, &audio).expect("score") > 0.5);
    }

    #[test]
    fn byte_fingerprint_distinguishes_same_caption() {
        let embedder = HashingMultimodalEmbedder::default();
        let first = embedder
            .embed_media(Modality::Image, b"aaa", "same caption")
            .expect("embed");
        let second = embedder
            .embed_media(Modality::Image, b"bbb", "same caption")
            .expect("embed");
        assert_ne!(first, second);
    }

    #[test]
    fn deterministic_and_dimension_checked() {
        let embedder = HashingMultimodalEmbedder::new(64).expect("new");
        let inputs = [
            MultimodalInput::text("hybrid retrieval"),
            MultimodalInput::media(Modality::Video, b"mp4", "a clip"),
        ];
        let first = embedder.embed_multimodal(&inputs).expect("first");
        let second = embedder.embed_multimodal(&inputs).expect("second");
        assert_eq!(first, second);
        assert!(first.iter().all(|vector| vector.len() == 64));
        assert!(HashingMultimodalEmbedder::new(0).is_err());
        assert!(cross_modal_similarity(&[1.0], &[1.0, 2.0]).is_err());
    }

    #[test]
    fn modality_parse_roundtrips() {
        for (name, modality) in [
            ("text", Modality::Text),
            ("image", Modality::Image),
            ("audio", Modality::Audio),
            ("video", Modality::Video),
        ] {
            assert_eq!(Modality::parse(name), Some(modality));
            assert_eq!(modality.as_str(), name);
        }
        assert_eq!(Modality::parse("unknown"), None);
    }

    #[cfg(feature = "mock")]
    #[test]
    fn text_provider_adapter_exposes_real_provider() {
        let provider = Arc::new(HashingEmbedder::new(64).expect("provider"));
        let adapter = TextProviderMultimodalEmbedder::new(provider);
        let raw = adapter.embed_text_raw(&["plain text"]).expect("raw");
        assert_eq!(raw.len(), 1);
        assert_eq!(raw[0].len(), 64);
        assert_eq!(adapter.dimension(), DEFAULT_SHARED_DIM);
        let shared = adapter
            .embed_text(&["plain text"])
            .expect("shared")
            .remove(0);
        assert_eq!(shared.len(), DEFAULT_SHARED_DIM);
    }
}
