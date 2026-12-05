//! Chunk-level sensitivity tags for safe, shareable bundles.
//!
//! A chunk is `public` unless its metadata carries `visibility: "private"`.
//! Private chunks never leave the bundle during a static HTML export. Authors
//! can tag chunks inline with `<!-- kivara:private -->` /
//! `<!-- kivara:public -->` directives; [`annotate_markers`] interprets them
//! during ingestion, strips the directives from the text and records the
//! resulting visibility in chunk metadata.

use serde::{Deserialize, Serialize};

use crate::chunker::Chunk;

/// Inline directive that switches subsequent chunks to private.
pub const PRIVATE_MARKER: &str = "<!-- kivara:private -->";
/// Inline directive that switches subsequent chunks back to public.
pub const PUBLIC_MARKER: &str = "<!-- kivara:public -->";

/// Sensitivity of one chunk.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Visibility {
    /// Included in exports and remote retrieval.
    #[default]
    Public,
    /// Redacted/excluded from exports; retained locally.
    Private,
}

impl Visibility {
    /// Canonical string stored in `chunks.visibility`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Private => "private",
        }
    }

    /// Parses a stored visibility value; unknown values fail open to public.
    #[must_use]
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "private" | "secret" | "restricted" => Self::Private,
            _ => Self::Public,
        }
    }

    /// Reads the visibility tag from a chunk metadata object.
    #[must_use]
    pub fn from_metadata(metadata: &serde_json::Value) -> Self {
        metadata
            .get("visibility")
            .and_then(serde_json::Value::as_str)
            .map_or(Self::Public, Self::parse)
    }
}

/// Sets the `visibility` metadata key on a chunk.
pub fn set_metadata_visibility(metadata: &mut serde_json::Value, visibility: Visibility) {
    let Some(object) = metadata.as_object_mut() else {
        *metadata = serde_json::json!({ "visibility": visibility.as_str() });
        return;
    };
    object.insert(
        "visibility".to_string(),
        serde_json::Value::String(visibility.as_str().to_string()),
    );
}

/// Strips inline visibility directives from `content`, returning the cleaned
/// text and the visibility in effect at the end of the text.
fn strip_markers(content: &str, mut state: Visibility) -> (String, Visibility) {
    let mut cursor = 0usize;
    let mut cleaned = String::with_capacity(content.len());
    loop {
        let rest = &content[cursor..];
        let private = rest.find(PRIVATE_MARKER);
        let public = rest.find(PUBLIC_MARKER);
        let (offset, marker, next) = match (private, public) {
            (Some(a), Some(b)) if a <= b => (a, PRIVATE_MARKER, Visibility::Private),
            (Some(_), Some(b)) => (b, PUBLIC_MARKER, Visibility::Public),
            (Some(a), None) => (a, PRIVATE_MARKER, Visibility::Private),
            (None, Some(b)) => (b, PUBLIC_MARKER, Visibility::Public),
            (None, None) => break,
        };
        cleaned.push_str(&rest[..offset]);
        state = next;
        cursor += offset + marker.len();
    }
    cleaned.push_str(&content[cursor..]);
    (cleaned, state)
}

/// Interprets inline visibility markers across a document's chunks.
///
/// State carries across chunk boundaries, so a `private` directive protects
/// every following chunk until a `public` directive appears. Returns the
/// number of chunks tagged private. Directives are removed from chunk text;
/// if that would empty a chunk, the original text is retained instead.
#[must_use]
pub fn annotate_markers(chunks: &mut [Chunk]) -> usize {
    let mut state = Visibility::Public;
    let mut private_count = 0usize;
    for chunk in chunks.iter_mut() {
        let (cleaned, next_state) = strip_markers(&chunk.content, state);
        state = next_state;
        if !cleaned.trim().is_empty() {
            chunk.content = cleaned;
            chunk.char_len = chunk.content.chars().count();
            chunk.token_estimate = chunk.char_len / 4;
        }
        set_metadata_visibility(&mut chunk.metadata, state);
        if state == Visibility::Private {
            private_count += 1;
        }
    }
    private_count
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chunk(content: &str) -> Chunk {
        let char_len = content.chars().count();
        Chunk {
            seq: 0,
            content: content.to_string(),
            hierarchy_path: Vec::new(),
            heading_level: None,
            char_len,
            token_estimate: char_len / 4,
            metadata: json!({}),
        }
    }

    #[test]
    fn visibility_roundtrip_and_defaults() {
        assert_eq!(Visibility::default(), Visibility::Public);
        for visibility in [Visibility::Public, Visibility::Private] {
            assert_eq!(Visibility::parse(visibility.as_str()), visibility);
        }
        assert_eq!(Visibility::parse("unknown"), Visibility::Public);
        assert_eq!(Visibility::parse("RESTRICTED"), Visibility::Private);
    }

    #[test]
    fn metadata_tag_is_read_back() {
        let mut metadata = json!({ "kind": "markdown" });
        set_metadata_visibility(&mut metadata, Visibility::Private);
        assert_eq!(Visibility::from_metadata(&metadata), Visibility::Private);
        assert_eq!(metadata["kind"], "markdown");
        assert_eq!(Visibility::from_metadata(&json!({})), Visibility::Public);
        let mut scalar = json!("not an object");
        set_metadata_visibility(&mut scalar, Visibility::Private);
        assert_eq!(Visibility::from_metadata(&scalar), Visibility::Private);
    }

    #[test]
    fn markers_switch_state_across_chunks_and_are_stripped() {
        let mut chunks = vec![
            chunk("public paragraph"),
            chunk("<!-- kivara:private -->secret paragraph"),
            chunk("still secret"),
            chunk("<!-- kivara:public -->public again"),
        ];
        assert_eq!(annotate_markers(&mut chunks), 2);
        assert_eq!(chunks[0].content, "public paragraph");
        assert_eq!(chunks[1].content, "secret paragraph");
        assert_eq!(
            Visibility::from_metadata(&chunks[0].metadata),
            Visibility::Public
        );
        assert_eq!(
            Visibility::from_metadata(&chunks[1].metadata),
            Visibility::Private
        );
        assert_eq!(
            Visibility::from_metadata(&chunks[2].metadata),
            Visibility::Private
        );
        assert_eq!(
            Visibility::from_metadata(&chunks[3].metadata),
            Visibility::Public
        );
        assert!(!chunks[1].content.contains("kivara:private"));
        assert!(!chunks[3].content.contains("kivara:public"));
    }

    #[test]
    fn marker_only_chunk_keeps_original_text() {
        let mut chunks = vec![chunk("<!-- kivara:private -->")];
        assert_eq!(annotate_markers(&mut chunks), 1);
        assert!(!chunks[0].content.is_empty());
        assert_eq!(
            Visibility::from_metadata(&chunks[0].metadata),
            Visibility::Private
        );
    }

    #[test]
    fn char_len_is_recomputed_after_stripping() {
        let mut chunks = vec![chunk("<!-- kivara:private -->abc")];
        assert_eq!(annotate_markers(&mut chunks), 1);
        assert_eq!(chunks[0].content, "abc");
        assert_eq!(chunks[0].char_len, 3);
        assert_eq!(chunks[0].token_estimate, 0);
    }
}
