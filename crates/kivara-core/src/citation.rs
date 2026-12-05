//! Exact page and line provenance for retrieved chunks.
//!
//! Locations are derived once at ingestion from the original document text:
//! form-feed characters delimit PDF pages, and newline offsets give inclusive
//! `line_start..=line_end` ranges for code, Markdown and plain text. The
//! result is stored both in `chunks` columns and in the chunk's JSON metadata,
//! then surfaced on [`SearchHit`] so CLI and Studio can print exact citations.

use serde_json::{Map, Value, json};

use crate::search::SearchHit;

/// Metadata key holding the 1-based PDF page number.
pub const PAGE_KEY: &str = "page_number";
/// Metadata key holding the inclusive first line.
pub const LINE_START_KEY: &str = "line_start";
/// Metadata key holding the inclusive last line.
pub const LINE_END_KEY: &str = "line_end";

/// Exact location of one chunk within its source document.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChunkLocation {
    /// 1-based page number (`None` for non-paginated sources).
    pub page_number: Option<u32>,
    /// Inclusive 1-based first line.
    pub line_start: Option<usize>,
    /// Inclusive 1-based last line.
    pub line_end: Option<usize>,
}

impl ChunkLocation {
    /// Reads a location from chunk metadata, tolerating missing fields.
    #[must_use]
    pub fn from_metadata(metadata: &Value) -> Self {
        let number = |key: &str| -> Option<u64> {
            metadata.get(key).and_then(|value| match value {
                Value::Number(number) => number.as_u64(),
                Value::String(text) => text.parse().ok(),
                _ => None,
            })
        };
        Self {
            page_number: number(PAGE_KEY).and_then(|value| u32::try_from(value).ok()),
            line_start: number(LINE_START_KEY).and_then(|value| usize::try_from(value).ok()),
            line_end: number(LINE_END_KEY).and_then(|value| usize::try_from(value).ok()),
        }
    }

    /// Writes this location into a copy of `metadata`.
    #[must_use]
    pub fn merge_into(self, metadata: &Value) -> Value {
        let mut object = match metadata {
            Value::Object(existing) => existing.clone(),
            _ => Map::new(),
        };
        if let Some(page) = self.page_number {
            object.insert(PAGE_KEY.into(), json!(page));
        }
        if let Some(start) = self.line_start {
            object.insert(LINE_START_KEY.into(), json!(start));
        }
        if let Some(end) = self.line_end {
            object.insert(LINE_END_KEY.into(), json!(end));
        }
        Value::Object(object)
    }

    /// Human-readable citation suffix, e.g. `p. 3, lines 12-18`.
    #[must_use]
    pub fn render(self) -> String {
        let mut parts = Vec::with_capacity(2);
        if let Some(page) = self.page_number {
            parts.push(format!("p. {page}"));
        }
        match (self.line_start, self.line_end) {
            (Some(start), Some(end)) if start == end => parts.push(format!("line {start}")),
            (Some(start), Some(end)) => parts.push(format!("lines {start}-{end}")),
            (Some(start), None) => parts.push(format!("line {start}")),
            _ => {}
        }
        parts.join(", ")
    }
}

/// 1-based line number at `byte` in `text`.
fn line_at(text: &str, byte: usize) -> usize {
    let bounded = byte.min(text.len());
    1 + text.as_bytes()[..bounded]
        .iter()
        .filter(|byte| **byte == b'\n')
        .count()
}

/// 1-based page number at `byte`, split on form feeds (PDF page breaks).
fn page_at(text: &str, byte: usize) -> u32 {
    let bounded = byte.min(text.len());
    1 + text.as_bytes()[..bounded]
        .iter()
        .filter(|byte| **byte == 0x0c)
        .count() as u32
}

/// Computes the location of a chunk by locating its first line in `text`.
///
/// Search starts at `cursor` so chunks are resolved in document order even
/// when identical lines repeat. Returns the ending cursor for the next chunk.
#[must_use]
pub fn locate_chunk(text: &str, content: &str, cursor: usize) -> (ChunkLocation, usize) {
    let first_line = content.lines().next().unwrap_or_default().trim();
    let needle = if first_line.is_empty() {
        content.trim()
    } else {
        first_line
    };
    let start = if needle.is_empty() {
        cursor.min(text.len())
    } else {
        text.get(cursor..)
            .and_then(|tail| tail.find(needle))
            .map(|offset| cursor + offset)
            .or_else(|| text.find(needle))
            .unwrap_or(cursor.min(text.len()))
    };
    let length = content.len().min(text.len().saturating_sub(start));
    let end = start + length;
    let (line_start, line_end) = if content.is_empty() {
        (None, None)
    } else {
        (
            Some(line_at(text, start)),
            Some(line_at(text, end.saturating_sub(1)).max(line_at(text, start))),
        )
    };
    (
        ChunkLocation {
            page_number: if text.as_bytes().contains(&0x0c) {
                Some(page_at(text, start))
            } else {
                None
            },
            line_start,
            line_end,
        },
        end.min(text.len()),
    )
}

/// Annotates every chunk's metadata with its exact location.
///
/// The input slice is mutated in place; metadata objects are rebuilt only
/// when a location is actually available.
pub fn annotate_chunks(text: &str, chunks: &mut [crate::Chunk]) {
    let mut cursor = 0usize;
    for chunk in chunks.iter_mut() {
        let (location, next) = locate_chunk(text, &chunk.content, cursor);
        cursor = next.max(cursor);
        if location != ChunkLocation::default() {
            chunk.metadata = location.merge_into(&chunk.metadata);
        }
    }
}

/// Formats a complete citation for one hit: `[n] path > heading (p. 1, lines 4-9)`.
#[must_use]
pub fn format_citation(index: usize, hit: &SearchHit) -> String {
    let stored = ChunkLocation::from_metadata(&hit.metadata);
    let location = ChunkLocation {
        page_number: hit.page_number.or(stored.page_number),
        line_start: hit.line_start.or(stored.line_start),
        line_end: hit.line_end.or(stored.line_end),
    };
    let hierarchy = if hit.hierarchy_path.is_empty() {
        "-"
    } else {
        &hit.hierarchy_path
    };
    let suffix = location.render();
    if suffix.is_empty() {
        format!("[{index}] {} > {}", hit.document_path, hierarchy)
    } else {
        format!("[{index}] {} > {} ({suffix})", hit.document_path, hierarchy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_and_page_ranges_are_exact() {
        let text = "alpha\nbeta\ngamma\n\x0c\ndelta\nepsilon\n";
        let (loc, _) = locate_chunk(text, "beta\ngamma", 0);
        assert_eq!(loc.line_start, Some(2));
        assert_eq!(loc.line_end, Some(3));
        assert_eq!(loc.page_number, Some(1));
        assert_eq!(loc.render(), "p. 1, lines 2-3");
        let (second, _) = locate_chunk(text, "delta\nepsilon", 12);
        assert_eq!(second.page_number, Some(2));
        assert_eq!(second.line_start, Some(5));
    }

    #[test]
    fn metadata_roundtrip_and_citation_format() {
        let metadata = json!({"kind": "text"});
        let loc = ChunkLocation {
            page_number: Some(4),
            line_start: Some(10),
            line_end: Some(12),
        };
        let merged = loc.merge_into(&metadata);
        assert_eq!(merged["kind"], "text");
        assert_eq!(ChunkLocation::from_metadata(&merged), loc);
        let mut chunk = crate::Chunk {
            seq: 0,
            content: "hello world".into(),
            hierarchy_path: Vec::new(),
            heading_level: None,
            char_len: 11,
            token_estimate: 3,
            metadata,
        };
        annotate_chunks("hello world\nsecond", std::slice::from_mut(&mut chunk));
        assert_eq!(
            ChunkLocation::from_metadata(&chunk.metadata).line_start,
            Some(1)
        );
    }

    #[test]
    fn repeated_lines_resolve_in_order() {
        let text = "Title\nrepeat\nA\nrepeat\nB\n";
        let mut chunks = [
            crate::Chunk {
                seq: 0,
                content: "repeat\nA".into(),
                hierarchy_path: Vec::new(),
                heading_level: None,
                char_len: 8,
                token_estimate: 2,
                metadata: json!({}),
            },
            crate::Chunk {
                seq: 1,
                content: "repeat\nB".into(),
                hierarchy_path: Vec::new(),
                heading_level: None,
                char_len: 8,
                token_estimate: 2,
                metadata: json!({}),
            },
        ];
        annotate_chunks(text, &mut chunks);
        assert_eq!(
            ChunkLocation::from_metadata(&chunks[0].metadata).line_start,
            Some(2)
        );
        assert_eq!(
            ChunkLocation::from_metadata(&chunks[1].metadata).line_start,
            Some(4)
        );
    }

    #[test]
    fn citation_prefers_direct_hit_location_fields() {
        let hit = SearchHit {
            chunk_id: 1,
            document_id: 1,
            document_path: "a.md".into(),
            collection: "default".into(),
            seq: 0,
            content: "x".into(),
            hierarchy_path: String::new(),
            metadata: json!({}),
            score: 0.5,
            source: crate::SearchSource::Lexical,
            page_number: Some(2),
            line_start: Some(7),
            line_end: Some(9),
        };
        assert_eq!(format_citation(1, &hit), "[1] a.md > - (p. 2, lines 7-9)");
    }
}
