//! Unified multimodal `.kiv` assets.
//!
//! Images (`.png`, `.jpg`, `.webp`), audio (`.wav`, `.mp3`, `.ogg`) and video
//! (`.mp4`, `.mkv`) live inside the single `.kiv` bundle next to text chunks.
//! This module is deliberately **metadata-only**: it never decodes pixels or
//! audio samples. Instead it validates container magic bytes, reads dimensions
//! and durations from headers, and enforces strict resource bounds before any
//! payload is accepted. That keeps the engine pure-Rust, `unsafe`-free and
//! resistant to decompression/pixel bombs.
//!
//! Payloads are stored as zlib-compressed blobs with a bounded decompressor,
//! thumbnails are deterministic 32×32 PNG patterns derived from the content
//! hash (not decoded previews), and retrieval exposes zero-copy `&[u8]`
//! windows over the compressed bytes. Caption/transcript text is supplied by
//! the caller; this module performs no transcription.

use std::io::{Read, Write};

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors raised while probing, compressing or filtering media assets.
#[derive(Debug, Error)]
pub enum MediaError {
    /// The extension or magic bytes are not a supported media container.
    #[error("unsupported media format: {0}")]
    UnsupportedFormat(String),
    /// The container header is truncated or internally inconsistent.
    #[error("malformed media container: {0}")]
    Malformed(String),
    /// A configured security bound was crossed.
    #[error("media limit exceeded: {kind} (limit {limit})")]
    LimitExceeded {
        /// Which bound was crossed.
        kind: &'static str,
        /// Human-readable bound.
        limit: String,
    },
    /// Compression or decompression failed.
    #[error("media compression failure: {0}")]
    Compression(String),
    /// A media filter was malformed.
    #[error("invalid media filter: {0}")]
    InvalidFilter(String),
}

/// The three media families natively indexed inside a `.kiv` bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MediaType {
    /// Raster images.
    Image,
    /// Audio recordings and transcripts.
    Audio,
    /// Video containers with segment descriptors.
    Video,
}

impl MediaType {
    /// Canonical lowercase name persisted in the database.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
        }
    }

    /// Parses a canonical name or a small set of friendly aliases.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "image" | "img" | "photo" | "picture" => Some(Self::Image),
            "audio" | "sound" | "voice" => Some(Self::Audio),
            "video" | "movie" | "clip" => Some(Self::Video),
            _ => None,
        }
    }

    /// Maps a lowercase file extension to its media family and MIME type.
    #[must_use]
    pub fn from_extension(extension: &str) -> Option<(Self, &'static str)> {
        match extension.to_ascii_lowercase().as_str() {
            "png" => Some((Self::Image, "image/png")),
            "jpg" | "jpeg" => Some((Self::Image, "image/jpeg")),
            "webp" => Some((Self::Image, "image/webp")),
            "wav" => Some((Self::Audio, "audio/wav")),
            "mp3" => Some((Self::Audio, "audio/mpeg")),
            "ogg" | "oga" => Some((Self::Audio, "audio/ogg")),
            "mp4" | "m4v" => Some((Self::Video, "video/mp4")),
            "mkv" | "webm" => Some((Self::Video, "video/x-matroska")),
            _ => None,
        }
    }
}

/// Hard security bounds applied to every media asset before it is accepted.
///
/// These are the decompression/pixel/size guards for the unified bundle:
/// nothing is decoded, so the worst case is a bounded header parse plus a
/// bounded zlib inflate of an already-validated blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaLimits {
    /// Maximum size of an incoming raw asset.
    pub max_asset_bytes: u64,
    /// Maximum size of the stored (compressed) payload.
    pub max_stored_bytes: u64,
    /// Maximum size accepted when inflating a stored payload.
    pub max_decompressed_bytes: u64,
    /// Maximum `width * height` accepted from an image header.
    pub max_pixels: u64,
    /// Maximum single image dimension.
    pub max_dimension: u32,
    /// Maximum reported media duration.
    pub max_duration_ms: u64,
    /// Maximum caption length.
    pub max_caption_chars: usize,
    /// Maximum generated thumbnail size.
    pub max_thumbnail_bytes: usize,
    /// Maximum number of video segment descriptors.
    pub max_segments: usize,
    /// Chunk size used by zero-copy streaming views.
    pub max_stream_chunk: usize,
}

impl Default for MediaLimits {
    fn default() -> Self {
        Self {
            max_asset_bytes: 32 * 1024 * 1024,
            max_stored_bytes: 32 * 1024 * 1024,
            max_decompressed_bytes: 64 * 1024 * 1024,
            max_pixels: 50_000_000,
            max_dimension: 20_000,
            max_duration_ms: 4 * 60 * 60 * 1000,
            max_caption_chars: 8_192,
            max_thumbnail_bytes: 256 * 1024,
            max_segments: 512,
            max_stream_chunk: 64 * 1024,
        }
    }
}

impl MediaLimits {
    fn check_bytes(&self, size: u64, kind: &'static str, limit: u64) -> Result<(), MediaError> {
        if size > limit {
            return Err(MediaError::LimitExceeded {
                kind,
                limit: format!("{limit} bytes"),
            });
        }
        Ok(())
    }

    fn check_pixels(&self, width: u32, height: u32) -> Result<(), MediaError> {
        if u64::from(width) > u64::from(self.max_dimension)
            || u64::from(height) > u64::from(self.max_dimension)
        {
            return Err(MediaError::LimitExceeded {
                kind: "image dimension",
                limit: format!("{} px", self.max_dimension),
            });
        }
        let pixels = u64::from(width).saturating_mul(u64::from(height));
        if pixels > self.max_pixels {
            return Err(MediaError::LimitExceeded {
                kind: "image pixels",
                limit: format!("{} px", self.max_pixels),
            });
        }
        Ok(())
    }

    fn check_duration(&self, duration_ms: u64) -> Result<(), MediaError> {
        if duration_ms > self.max_duration_ms {
            return Err(MediaError::LimitExceeded {
                kind: "media duration",
                limit: format!("{} ms", self.max_duration_ms),
            });
        }
        Ok(())
    }
}

/// Structured metadata extracted from a media container.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaMetadata {
    /// Media family.
    pub media_type: MediaType,
    /// MIME type derived from the extension.
    pub mime: String,
    /// Original (uncompressed) byte size.
    pub byte_size: u64,
    /// Duration, when the container reports one.
    pub duration_ms: Option<u64>,
    /// Pixel width for images/video.
    pub width: Option<u32>,
    /// Pixel height for images/video.
    pub height: Option<u32>,
    /// Human- or model-provided caption used for cross-modal text ↔ media.
    pub caption: String,
    /// Number of bounded video segment descriptors (0 for non-video).
    pub segments: u32,
}

/// One bounded time segment of a video asset (no frame decoding is performed).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaSegment {
    /// 0-based segment index.
    pub index: u32,
    /// Inclusive start offset.
    pub start_ms: u64,
    /// Exclusive end offset.
    pub end_ms: u64,
    /// Approximate byte offset of the segment within the payload.
    pub byte_offset: u64,
}

/// A complete stored media asset: compressed payload plus derived artifacts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaAsset {
    /// Extracted metadata.
    pub metadata: MediaMetadata,
    /// BLAKE3 hex hash of the raw bytes (deduplication key).
    pub content_hash: String,
    /// Size of [`Self::payload`].
    pub stored_bytes: usize,
    /// Compression scheme (`zlib`).
    pub compression: String,
    /// Deterministic PNG thumbnail blob.
    pub thumbnail: Vec<u8>,
    /// zlib-compressed raw asset bytes.
    pub payload: Vec<u8>,
}

impl MediaAsset {
    /// Zero-copy view of the stored (compressed) bytes.
    #[must_use]
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    /// Zero-copy streaming view: yields borrowed windows over the stored
    /// bytes, so retrieval never clones the payload.
    #[must_use]
    pub fn stream(&self, chunk_size: usize) -> MediaStream<'_> {
        MediaStream {
            bytes: &self.payload,
            chunk_size: chunk_size.clamp(1, 64 * 1024 * 1024),
            offset: 0,
        }
    }

    /// Bounded inflation of the stored payload.
    ///
    /// # Errors
    /// Fails when the blob is corrupt or inflates beyond the configured bound.
    pub fn decompress(&self, limits: &MediaLimits) -> Result<Vec<u8>, MediaError> {
        decompress_payload(&self.payload, limits)
    }

    /// Bounded video segment descriptors derived from the reported duration.
    #[must_use]
    pub fn segments(&self) -> Vec<MediaSegment> {
        segment_descriptors(
            self.metadata.duration_ms,
            self.metadata.byte_size,
            self.metadata.segments,
        )
    }
}

/// Iterator of borrowed byte windows over a [`MediaAsset`] payload.
pub struct MediaStream<'a> {
    bytes: &'a [u8],
    chunk_size: usize,
    offset: usize,
}

impl<'a> Iterator for MediaStream<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<Self::Item> {
        if self.offset >= self.bytes.len() {
            return None;
        }
        let end = (self.offset + self.chunk_size).min(self.bytes.len());
        let slice = &self.bytes[self.offset..end];
        self.offset = end;
        Some(slice)
    }
}

/// Filter for media listing and cross-modal search.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaFilter {
    /// Restrict to one media family.
    pub media_type: Option<MediaType>,
    /// Restrict to one logical collection.
    pub collection: Option<String>,
    /// Inclusive lower bound on duration.
    pub min_duration_ms: Option<u64>,
    /// Inclusive upper bound on duration.
    pub max_duration_ms: Option<u64>,
    /// Inclusive lower bound on width.
    pub min_width: Option<u32>,
    /// Inclusive upper bound on width.
    pub max_width: Option<u32>,
    /// Inclusive lower bound on height.
    pub min_height: Option<u32>,
    /// Inclusive upper bound on height.
    pub max_height: Option<u32>,
    /// Inclusive lower bound on raw byte size.
    pub min_byte_size: Option<u64>,
    /// Inclusive upper bound on raw byte size.
    pub max_byte_size: Option<u64>,
    /// Case-insensitive caption substring.
    pub caption_contains: Option<String>,
    /// Exclude `private` assets (used by HTML export / public previews).
    pub public_only: bool,
}

impl MediaFilter {
    /// Whether one asset passes every configured restriction.
    #[must_use]
    pub fn matches(&self, metadata: &MediaMetadata, visibility: &str) -> bool {
        if self.public_only && visibility != "public" {
            return false;
        }
        if self
            .media_type
            .is_some_and(|value| value != metadata.media_type)
        {
            return false;
        }
        if self
            .min_byte_size
            .is_some_and(|min| metadata.byte_size < min)
        {
            return false;
        }
        if self
            .max_byte_size
            .is_some_and(|max| metadata.byte_size > max)
        {
            return false;
        }
        if self
            .min_duration_ms
            .is_some_and(|min| metadata.duration_ms.is_none_or(|value| value < min))
        {
            return false;
        }
        if self
            .max_duration_ms
            .is_some_and(|max| metadata.duration_ms.is_none_or(|value| value > max))
        {
            return false;
        }
        if self
            .min_width
            .is_some_and(|min| metadata.width.is_none_or(|value| value < min))
        {
            return false;
        }
        if self
            .max_width
            .is_some_and(|max| metadata.width.is_none_or(|value| value > max))
        {
            return false;
        }
        if self
            .min_height
            .is_some_and(|min| metadata.height.is_none_or(|value| value < min))
        {
            return false;
        }
        if self
            .max_height
            .is_some_and(|max| metadata.height.is_none_or(|value| value > max))
        {
            return false;
        }
        if self.caption_contains.as_ref().is_some_and(|needle| {
            !metadata
                .caption
                .to_lowercase()
                .contains(&needle.to_lowercase())
        }) {
            return false;
        }
        true
    }

    /// Rejects inverted ranges so callers cannot silently request nothing.
    ///
    /// # Errors
    /// Fails when a lower bound exceeds its upper bound.
    pub fn validate(&self) -> Result<(), MediaError> {
        let pairs = [
            ("duration", self.min_duration_ms, self.max_duration_ms),
            ("byte size", self.min_byte_size, self.max_byte_size),
        ];
        for (name, min, max) in pairs {
            if let (Some(min), Some(max)) = (min, max)
                && min > max
            {
                return Err(MediaError::InvalidFilter(format!(
                    "{name} lower bound {min} exceeds upper bound {max}"
                )));
            }
        }
        let sized = [
            (
                "width",
                self.min_width.map(u64::from),
                self.max_width.map(u64::from),
            ),
            (
                "height",
                self.min_height.map(u64::from),
                self.max_height.map(u64::from),
            ),
        ];
        for (name, min, max) in sized {
            if let (Some(min), Some(max)) = (min, max)
                && min > max
            {
                return Err(MediaError::InvalidFilter(format!(
                    "{name} lower bound {min} exceeds upper bound {max}"
                )));
            }
        }
        Ok(())
    }
}

/// One cross-modal search result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaHit {
    /// Asset row id.
    pub id: i64,
    /// Caller-supplied path key.
    pub document_path: String,
    /// Logical collection.
    pub collection: String,
    /// Extracted metadata.
    pub metadata: MediaMetadata,
    /// Similarity score (higher is better).
    pub score: f32,
    /// Retrieval lane: `vector`, `caption` or `hybrid`.
    pub lane: String,
    /// Base64-free PNG thumbnail bytes (may be empty).
    pub thumbnail: Vec<u8>,
}

// ---------------------------------------------------------------------------
// Probing
// ---------------------------------------------------------------------------

fn be_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset + 2)?;
    Some(u16::from_be_bytes([slice[0], slice[1]]))
}

fn be_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset + 4)?;
    Some(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn le_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset + 2)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn le_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn le_u64(bytes: &[u8], offset: usize) -> Option<u64> {
    let slice = bytes.get(offset..offset + 8)?;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn u24_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset + 3)?;
    Some(u32::from(slice[0]) | (u32::from(slice[1]) << 8) | (u32::from(slice[2]) << 16))
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    (0..=haystack.len() - needle.len())
        .find(|&index| &haystack[index..index + needle.len()] == needle)
}

fn extension_of(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or("")
}

/// Probes and validates a media asset, producing structured metadata.
///
/// `name` supplies the extension; `bytes` supplies the container magic. Both
/// must agree on the media family. No pixel/audio decoding is performed.
///
/// # Errors
/// Fails on unsupported/malformed containers or when a [`MediaLimits`] bound
/// is crossed.
pub fn probe_media(
    name: &str,
    bytes: &[u8],
    caption: &str,
    limits: &MediaLimits,
) -> Result<MediaMetadata, MediaError> {
    let extension = extension_of(name);
    let (media_type, mime) = MediaType::from_extension(extension).ok_or_else(|| {
        MediaError::UnsupportedFormat(format!("unknown extension `.{extension}`"))
    })?;
    limits.check_bytes(bytes.len() as u64, "asset size", limits.max_asset_bytes)?;
    if caption.chars().count() > limits.max_caption_chars {
        return Err(MediaError::LimitExceeded {
            kind: "caption length",
            limit: format!("{} chars", limits.max_caption_chars),
        });
    }

    let mut metadata = MediaMetadata {
        media_type,
        mime: mime.to_string(),
        byte_size: bytes.len() as u64,
        duration_ms: None,
        width: None,
        height: None,
        caption: caption.to_string(),
        segments: 0,
    };

    match media_type {
        MediaType::Image => {
            let (width, height) = probe_image(bytes, mime)?;
            limits.check_pixels(width, height)?;
            metadata.width = Some(width);
            metadata.height = Some(height);
        }
        MediaType::Audio => {
            metadata.duration_ms = Some(probe_audio_duration(bytes, mime)?);
        }
        MediaType::Video => {
            let (duration_ms, width, height) = probe_video(bytes, mime)?;
            metadata.duration_ms = duration_ms;
            metadata.width = width;
            metadata.height = height;
            metadata.segments = segment_count(duration_ms, limits.max_segments) as u32;
        }
    }
    if let Some(duration_ms) = metadata.duration_ms {
        limits.check_duration(duration_ms)?;
    }
    Ok(metadata)
}

fn probe_image(bytes: &[u8], mime: &str) -> Result<(u32, u32), MediaError> {
    match mime {
        "image/png" => {
            const SIGNATURE: &[u8] = &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
            if !bytes.starts_with(SIGNATURE) || bytes.len() < 24 {
                return Err(MediaError::Malformed(
                    "PNG signature or IHDR missing".into(),
                ));
            }
            let width = be_u32(bytes, 16)
                .ok_or_else(|| MediaError::Malformed("PNG width out of bounds".into()))?;
            let height = be_u32(bytes, 20)
                .ok_or_else(|| MediaError::Malformed("PNG height out of bounds".into()))?;
            Ok((width, height))
        }
        "image/jpeg" => {
            if !bytes.starts_with(&[0xff, 0xd8, 0xff]) {
                return Err(MediaError::Malformed("JPEG SOI marker missing".into()));
            }
            let mut offset = 2usize;
            while offset + 9 < bytes.len() {
                if bytes[offset] != 0xff {
                    offset += 1;
                    continue;
                }
                let marker = bytes[offset + 1];
                // SOF0..SOF15 (excluding DHT/JPG/DAC) carry frame dimensions.
                let is_sof =
                    (0xc0..=0xcf).contains(&marker) && !matches!(marker, 0xc4 | 0xc8 | 0xcc);
                if is_sof {
                    let height = be_u16(bytes, offset + 5)
                        .ok_or_else(|| MediaError::Malformed("JPEG height truncated".into()))?;
                    let width = be_u16(bytes, offset + 7)
                        .ok_or_else(|| MediaError::Malformed("JPEG width truncated".into()))?;
                    return Ok((u32::from(width), u32::from(height)));
                }
                let length = be_u16(bytes, offset + 2)
                    .ok_or_else(|| MediaError::Malformed("JPEG segment length truncated".into()))?;
                if length < 2 {
                    return Err(MediaError::Malformed("JPEG segment length < 2".into()));
                }
                offset += 2 + usize::from(length);
            }
            Err(MediaError::Malformed("JPEG SOF marker not found".into()))
        }
        "image/webp" => {
            if bytes.len() < 16 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
                return Err(MediaError::Malformed(
                    "WebP RIFF/WEBP header missing".into(),
                ));
            }
            let chunk = &bytes[12..16];
            let data = 20usize;
            match chunk {
                b"VP8X" => {
                    let width = u24_le(bytes, data + 4)
                        .ok_or_else(|| MediaError::Malformed("VP8X width truncated".into()))?
                        + 1;
                    let height = u24_le(bytes, data + 7)
                        .ok_or_else(|| MediaError::Malformed("VP8X height truncated".into()))?
                        + 1;
                    Ok((width, height))
                }
                b"VP8 " => {
                    let frame = find_bytes(bytes, &[0x9d, 0x01, 0x2a])
                        .ok_or_else(|| MediaError::Malformed("VP8 frame header missing".into()))?;
                    let width = le_u16(bytes, frame + 3)
                        .ok_or_else(|| MediaError::Malformed("VP8 width truncated".into()))?
                        & 0x3fff;
                    let height = le_u16(bytes, frame + 5)
                        .ok_or_else(|| MediaError::Malformed("VP8 height truncated".into()))?
                        & 0x3fff;
                    Ok((u32::from(width), u32::from(height)))
                }
                b"VP8L" => {
                    let b1 = *bytes
                        .get(data + 1)
                        .ok_or_else(|| MediaError::Malformed("VP8L header truncated".into()))?;
                    let b2 = *bytes
                        .get(data + 2)
                        .ok_or_else(|| MediaError::Malformed("VP8L header truncated".into()))?;
                    let b3 = *bytes
                        .get(data + 3)
                        .ok_or_else(|| MediaError::Malformed("VP8L header truncated".into()))?;
                    let b4 = *bytes
                        .get(data + 4)
                        .ok_or_else(|| MediaError::Malformed("VP8L header truncated".into()))?;
                    let width = 1 + (u32::from(b1) | (u32::from(b2 & 0x3f) << 8));
                    let height = 1
                        + (u32::from(b2 >> 6)
                            | (u32::from(b3) << 2)
                            | (u32::from(b4 & 0x0f) << 10));
                    Ok((width, height))
                }
                _ => Err(MediaError::Malformed(
                    "unsupported WebP chunk (expected VP8X/VP8/VP8L)".into(),
                )),
            }
        }
        _ => Err(MediaError::UnsupportedFormat(mime.to_string())),
    }
}

fn probe_audio_duration(bytes: &[u8], mime: &str) -> Result<u64, MediaError> {
    match mime {
        "audio/wav" => {
            if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
                return Err(MediaError::Malformed("WAV RIFF/WAVE header missing".into()));
            }
            let mut offset = 12usize;
            let mut byte_rate: Option<u32> = None;
            let mut data_size: Option<u32> = None;
            while offset + 8 <= bytes.len() {
                let id = &bytes[offset..offset + 4];
                let size = le_u32(bytes, offset + 4)
                    .ok_or_else(|| MediaError::Malformed("WAV chunk size truncated".into()))?
                    as usize;
                let body = offset + 8;
                if id == b"fmt " && body + 16 <= bytes.len() {
                    byte_rate = le_u32(bytes, body + 8);
                }
                if id == b"data" {
                    data_size = Some(size as u32);
                    break;
                }
                offset = body + size + (size % 2);
            }
            let byte_rate = byte_rate
                .filter(|rate| *rate > 0)
                .ok_or_else(|| MediaError::Malformed("WAV fmt byte rate missing or zero".into()))?;
            let data_size =
                data_size.ok_or_else(|| MediaError::Malformed("WAV data chunk missing".into()))?;
            Ok(u64::from(data_size) * 1000 / u64::from(byte_rate))
        }
        "audio/mpeg" => {
            let mut start = 0usize;
            if bytes.starts_with(b"ID3") && bytes.len() >= 10 {
                let size = ((u32::from(bytes[6]) & 0x7f) << 21)
                    | ((u32::from(bytes[7]) & 0x7f) << 14)
                    | ((u32::from(bytes[8]) & 0x7f) << 7)
                    | (u32::from(bytes[9]) & 0x7f);
                start = 10 + size as usize;
            }
            // Locate the first MPEG frame sync and read its bitrate.
            const BITRATES: [u32; 15] = [
                0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
            ];
            let mut bitrate_kbps = 128u32;
            let mut frame_start = start;
            let mut found = false;
            for index in start..bytes.len().saturating_sub(3) {
                if bytes[index] == 0xff && (bytes[index + 1] & 0xe0) == 0xe0 {
                    let bitrate_index = usize::from((bytes[index + 2] >> 4) & 0x0f);
                    if let Some(value) = BITRATES.get(bitrate_index)
                        && *value > 0
                    {
                        bitrate_kbps = *value;
                    }
                    frame_start = index;
                    found = true;
                    break;
                }
            }
            if !found {
                return Err(MediaError::Malformed("MP3 frame sync not found".into()));
            }
            let audio_bytes = (bytes.len() - frame_start) as u64;
            Ok(audio_bytes * 8 / u64::from(bitrate_kbps))
        }
        "audio/ogg" => {
            let first = find_bytes(bytes, b"OggS")
                .ok_or_else(|| MediaError::Malformed("OggS page marker missing".into()))?;
            // Vorbis identification header: packet type 1, "vorbis", rate at +12.
            let mut rate = 48_000u64;
            let packet = first + 28;
            if bytes.get(packet..packet + 7) == Some(b"\x01vorbis".as_slice()) {
                rate = u64::from(
                    le_u32(bytes, packet + 12)
                        .ok_or_else(|| MediaError::Malformed("Vorbis rate truncated".into()))?,
                );
            } else if bytes.get(packet..packet + 8) == Some(b"OpusHead".as_slice()) {
                rate = 48_000;
            }
            let mut granule = 0u64;
            let mut cursor = 0usize;
            while let Some(page) = find_bytes(&bytes[cursor..], b"OggS") {
                let absolute = cursor + page;
                granule = le_u64(bytes, absolute + 6).unwrap_or(0);
                cursor = absolute + 4;
            }
            if rate == 0 {
                return Err(MediaError::Malformed("Ogg sample rate is zero".into()));
            }
            Ok(granule * 1000 / rate)
        }
        _ => Err(MediaError::UnsupportedFormat(mime.to_string())),
    }
}

type VideoProbe = (Option<u64>, Option<u32>, Option<u32>);

fn probe_video(bytes: &[u8], mime: &str) -> Result<VideoProbe, MediaError> {
    match mime {
        "video/mp4" => {
            if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
                return Err(MediaError::Malformed("MP4 ftyp box missing".into()));
            }
            let mut duration_ms = None;
            if let Some(mvhd) = find_bytes(bytes, b"mvhd") {
                let data = mvhd + 4;
                let version = *bytes
                    .get(data)
                    .ok_or_else(|| MediaError::Malformed("mvhd truncated".into()))?;
                if version == 0 {
                    let timescale = be_u32(bytes, data + 12)
                        .ok_or_else(|| MediaError::Malformed("mvhd timescale truncated".into()))?;
                    let duration = be_u32(bytes, data + 16)
                        .ok_or_else(|| MediaError::Malformed("mvhd duration truncated".into()))?;
                    if timescale > 0 {
                        duration_ms = Some(u64::from(duration) * 1000 / u64::from(timescale));
                    }
                } else {
                    let timescale = be_u32(bytes, data + 20)
                        .ok_or_else(|| MediaError::Malformed("mvhd timescale truncated".into()))?;
                    let duration = be_u32(bytes, data + 24)
                        .ok_or_else(|| MediaError::Malformed("mvhd duration truncated".into()))?;
                    if timescale > 0 {
                        duration_ms = Some(u64::from(duration) * 1000 / u64::from(timescale));
                    }
                }
            }
            let mut width = None;
            let mut height = None;
            if let Some(tkhd) = find_bytes(bytes, b"tkhd") {
                let data = tkhd + 4;
                if let (Some(raw_width), Some(raw_height)) =
                    (be_u32(bytes, data + 76), be_u32(bytes, data + 80))
                {
                    width = Some(raw_width >> 16);
                    height = Some(raw_height >> 16);
                }
            }
            if duration_ms.is_none() && width.is_none() {
                return Err(MediaError::Malformed(
                    "MP4 mvhd/tkhd boxes not found in first bytes".into(),
                ));
            }
            Ok((duration_ms, width, height))
        }
        "video/x-matroska" => {
            if !bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
                return Err(MediaError::Malformed("Matroska EBML magic missing".into()));
            }
            let mut duration_ms = None;
            if let Some(duration_id) = find_bytes(bytes, &[0x44, 0x89]) {
                let size_byte = *bytes.get(duration_id + 2).unwrap_or(&0);
                let float_len = (size_byte & 0x7f) as usize;
                if float_len == 4 || float_len == 8 {
                    let start = duration_id + 3;
                    if float_len == 4 {
                        if let Some(raw) = be_u32(bytes, start) {
                            duration_ms = Some((f32::from_bits(raw) / 1_000_000.0) as u64);
                        }
                    } else if let (Some(high), Some(low)) =
                        (be_u32(bytes, start), be_u32(bytes, start + 4))
                    {
                        let bits = (u64::from(high) << 32) | u64::from(low);
                        duration_ms = Some((f64::from_bits(bits) / 1_000_000.0) as u64);
                    }
                }
            }
            Ok((duration_ms, None, None))
        }
        _ => Err(MediaError::UnsupportedFormat(mime.to_string())),
    }
}

fn segment_count(duration_ms: Option<u64>, max_segments: usize) -> usize {
    match duration_ms {
        Some(duration) if duration > 0 => {
            let desired = (duration / 10_000).clamp(1, u64::from(u32::MAX)) as usize;
            desired.min(max_segments.max(1))
        }
        _ => max_segments.max(1),
    }
}

fn segment_descriptors(duration_ms: Option<u64>, byte_size: u64, count: u32) -> Vec<MediaSegment> {
    let count = count as usize;
    let duration = duration_ms.unwrap_or(0);
    let step_ms = if count > 0 {
        duration / count as u64
    } else {
        0
    };
    let step_bytes = if count > 0 {
        byte_size / count as u64
    } else {
        0
    };
    (0..count)
        .map(|index| {
            let start = u64::try_from(index).unwrap_or(0).saturating_mul(step_ms);
            let end = if index + 1 == count {
                duration
            } else {
                start.saturating_add(step_ms)
            };
            MediaSegment {
                index: u32::try_from(index).unwrap_or(u32::MAX),
                start_ms: start,
                end_ms: end,
                byte_offset: u64::try_from(index).unwrap_or(0).saturating_mul(step_bytes),
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Compression, thumbnails and asset construction
// ---------------------------------------------------------------------------

/// Compresses raw asset bytes into a bounded zlib blob.
///
/// # Errors
/// Fails on I/O errors from the encoder or when the result exceeds the bound.
pub fn compress_payload(bytes: &[u8], limits: &MediaLimits) -> Result<Vec<u8>, MediaError> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(bytes)
        .map_err(|error| MediaError::Compression(error.to_string()))?;
    let stored = encoder
        .finish()
        .map_err(|error| MediaError::Compression(error.to_string()))?;
    limits.check_bytes(
        stored.len() as u64,
        "stored payload size",
        limits.max_stored_bytes,
    )?;
    Ok(stored)
}

/// Inflates a stored payload with a hard output bound (bomb guard).
///
/// # Errors
/// Fails on corrupt data or when inflation exceeds `max_decompressed_bytes`.
pub fn decompress_payload(payload: &[u8], limits: &MediaLimits) -> Result<Vec<u8>, MediaError> {
    let cap = limits.max_decompressed_bytes.saturating_add(1);
    let mut decoder = ZlibDecoder::new(payload).take(cap);
    let mut out = Vec::new();
    decoder
        .read_to_end(&mut out)
        .map_err(|error| MediaError::Compression(error.to_string()))?;
    if out.len() as u64 > limits.max_decompressed_bytes {
        return Err(MediaError::LimitExceeded {
            kind: "decompressed payload size",
            limit: format!("{} bytes", limits.max_decompressed_bytes),
        });
    }
    Ok(out)
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for byte in bytes {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(kind);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
}

/// Builds a deterministic 32×32 RGB PNG thumbnail from a content hash.
///
/// This is a visual fingerprint, not a decoded downsample: identical bytes
/// always produce identical pixels, while a one-byte change shifts the whole
/// gradient. It keeps thumbnails dependency-free and `unsafe`-free.
///
/// # Errors
/// Fails when the generated PNG exceeds the configured thumbnail bound.
pub fn make_thumbnail(hash_hex: &str, limits: &MediaLimits) -> Result<Vec<u8>, MediaError> {
    const SIZE: usize = 32;
    let digest = blake3::hash(hash_hex.as_bytes());
    let seed = digest.as_bytes();
    let base = [seed[0], seed[1], seed[2]];
    let mut raw = Vec::with_capacity(SIZE * (1 + SIZE * 3));
    for y in 0..SIZE {
        raw.push(0); // filter: none
        for x in 0..SIZE {
            let checker = ((x / 4 + y / 4) & 1) == 1;
            let pattern = seed[(x + y * SIZE) % seed.len()];
            let shade = if checker { 48 } else { 0 };
            let gradient = ((x + y) * 3) as u8;
            raw.push(base[0].wrapping_add(gradient).wrapping_add(shade));
            raw.push(base[1].wrapping_add(pattern >> 2).wrapping_add(shade));
            raw.push(base[2].wrapping_add(gradient / 2).wrapping_add(shade));
        }
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    encoder
        .write_all(&raw)
        .map_err(|error| MediaError::Compression(error.to_string()))?;
    let idat = encoder
        .finish()
        .map_err(|error| MediaError::Compression(error.to_string()))?;

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(SIZE as u32).to_be_bytes());
    ihdr.extend_from_slice(&(SIZE as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB, no interlace

    let mut png = Vec::with_capacity(8 + 25 + idat.len() + 12 + 12);
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
    png_chunk(&mut png, b"IHDR", &ihdr);
    png_chunk(&mut png, b"IDAT", &idat);
    png_chunk(&mut png, b"IEND", &[]);

    if png.len() > limits.max_thumbnail_bytes {
        return Err(MediaError::LimitExceeded {
            kind: "thumbnail size",
            limit: format!("{} bytes", limits.max_thumbnail_bytes),
        });
    }
    Ok(png)
}

/// Probes, compresses and packages one media asset for storage.
///
/// # Errors
/// Fails on unsupported/malformed containers, bound violations or compression
/// failures.
pub fn build_media_asset(
    name: &str,
    bytes: &[u8],
    caption: &str,
    limits: &MediaLimits,
) -> Result<MediaAsset, MediaError> {
    let metadata = probe_media(name, bytes, caption, limits)?;
    let payload = compress_payload(bytes, limits)?;
    let content_hash = blake3::hash(bytes).to_hex().to_string();
    let thumbnail = make_thumbnail(&content_hash, limits)?;
    Ok(MediaAsset {
        metadata,
        content_hash,
        stored_bytes: payload.len(),
        compression: "zlib".to_string(),
        thumbnail,
        payload,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png_bytes() -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        out.extend_from_slice(&13u32.to_be_bytes());
        out.extend_from_slice(b"IHDR");
        out.extend_from_slice(&2u32.to_be_bytes());
        out.extend_from_slice(&3u32.to_be_bytes());
        out.extend_from_slice(&[8, 2, 0, 0, 0]);
        out.extend_from_slice(&[0, 0, 0, 0]);
        out
    }

    fn wav_bytes() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&36u32.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&8000u32.to_le_bytes());
        out.extend_from_slice(&8000u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&8000u32.to_le_bytes());
        out.extend_from_slice(&[0u8; 8000]);
        out
    }

    #[test]
    fn extension_and_magic_are_both_validated() {
        let limits = MediaLimits::default();
        let png = png_bytes();
        let metadata = probe_media("a.png", &png, "", &limits).expect("probe png");
        assert_eq!(metadata.media_type, MediaType::Image);
        assert_eq!(metadata.width, Some(2));
        assert_eq!(metadata.height, Some(3));
        assert_eq!(metadata.mime, "image/png");
        assert!(probe_media("a.png", b"not a png", "", &limits).is_err());
        assert!(probe_media("a.exe", &png, "", &limits).is_err());
    }

    #[test]
    fn wav_duration_is_read_from_headers() {
        let metadata =
            probe_media("a.wav", &wav_bytes(), "", &MediaLimits::default()).expect("probe wav");
        assert_eq!(metadata.duration_ms, Some(1000));
    }

    #[test]
    fn pixel_bomb_is_rejected() {
        let mut png = png_bytes();
        png[16..20].copy_from_slice(&20_001u32.to_be_bytes());
        let limits = MediaLimits::default();
        assert!(probe_media("a.png", &png, "", &limits).is_err());
    }

    #[test]
    fn payload_roundtrip_is_bounded() {
        let limits = MediaLimits::default();
        let raw = b"a small media payload that compresses well".repeat(20);
        let compressed = compress_payload(&raw, &limits).expect("compress");
        let restored = decompress_payload(&compressed, &limits).expect("decompress");
        assert_eq!(restored, raw);
        let tight = MediaLimits {
            max_decompressed_bytes: 8,
            ..MediaLimits::default()
        };
        assert!(decompress_payload(&compressed, &tight).is_err());
    }

    #[test]
    fn thumbnail_is_a_valid_png_and_is_deterministic() {
        let limits = MediaLimits::default();
        let first = make_thumbnail("abc", &limits).expect("thumb");
        let second = make_thumbnail("abc", &limits).expect("thumb");
        assert_eq!(first, second);
        assert_ne!(first, make_thumbnail("abd", &limits).expect("thumb"));
        assert!(first.starts_with(&[0x89, b'P', b'N', b'G']));
        assert!(first.windows(4).any(|window| window == b"IEND"));
    }

    #[test]
    fn asset_streams_zero_copy_windows() {
        let asset = build_media_asset("a.png", &png_bytes(), "diagram", &MediaLimits::default())
            .expect("asset");
        let total: usize = asset.stream(7).map(<[u8]>::len).sum();
        assert_eq!(total, asset.payload.len());
        assert_eq!(asset.metadata.caption, "diagram");
        assert_eq!(asset.segments().len(), 0);
    }

    #[test]
    fn media_filter_checks_family_duration_and_caption() {
        let mut metadata = MediaMetadata {
            media_type: MediaType::Audio,
            mime: "audio/wav".into(),
            byte_size: 100,
            duration_ms: Some(5_000),
            width: None,
            height: None,
            caption: "Amharic interview".into(),
            segments: 0,
        };
        let filter = MediaFilter {
            media_type: Some(MediaType::Audio),
            min_duration_ms: Some(1_000),
            max_duration_ms: Some(10_000),
            caption_contains: Some("amharic".into()),
            ..MediaFilter::default()
        };
        assert!(filter.matches(&metadata, "public"));
        metadata.duration_ms = Some(50_000);
        assert!(!filter.matches(&metadata, "public"));
        let public_only = MediaFilter {
            public_only: true,
            ..MediaFilter::default()
        };
        assert!(!public_only.matches(&metadata, "private"));
        assert!(public_only.matches(&metadata, "public"));
        let inverted = MediaFilter {
            min_duration_ms: Some(10),
            max_duration_ms: Some(1),
            ..MediaFilter::default()
        };
        assert!(inverted.validate().is_err());
    }
}
