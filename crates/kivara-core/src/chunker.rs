//! Structure-aware chunking for Markdown, code-fenced documents and plain text.
//!
//! The [`Chunker`] trait abstracts segmentation strategies. [`MarkdownChunker`]
//! respects ATX heading hierarchy and fenced code blocks, [`TextChunker`] splits
//! plain text on paragraph boundaries, and [`AutoChunker`] picks the right
//! strategy per document.
//!
//! Guarantees for every produced [`Chunk`]:
//! - boundaries align to sentence, whitespace or paragraph edges — never
//!   mid-word;
//! - fenced code blocks are atomic (a block is never split across chunks);
//! - every chunk carries its full heading [`Chunk::hierarchy_path`];
//! - consecutive chunks within a section share a configurable overlap tail;
//! - `content.chars().count() <= max_chars`, except chunks flagged
//!   `"oversized": true` in [`Chunk::metadata`] (atomic code blocks or single
//!   "words" larger than the budget). The heading line prefixed to a section's
//!   first chunk is also allowed to push that chunk slightly over `max_chars`
//!   — sizes are soft targets, boundaries are hard guarantees.

use serde::{Deserialize, Serialize};

use crate::error::{ChunkerError, Result};

/// Rough conversion factor for the cheap token estimate.
const CHARS_PER_TOKEN: f64 = 4.0;

/// Maximum characters kept from a heading title in a hierarchy path.
const MAX_HEADING_TITLE_CHARS: usize = 120;

/// Normalizes whitespace in text that will be stored as chunk content.
///
/// Horizontal whitespace runs (spaces and tabs) collapse to one space, and
/// runs of three or more newlines collapse to two. Single and double newlines
/// are preserved so Markdown tables and fenced code blocks stay readable on
/// inspection. Leading indentation is kept because it is structural in code
/// blocks and nested lists rather than excessive whitespace.
#[must_use]
pub fn normalize_chunk_text(text: &str) -> String {
    fn collapse_line(line: &str) -> String {
        let indent_len = line.len() - line.trim_start_matches([' ', '\t']).len();
        let (indent, rest) = line.split_at(indent_len);
        let mut out = String::with_capacity(line.len());
        out.push_str(indent);
        let mut pending_space = false;
        for ch in rest.trim_end_matches([' ', '\t']).chars() {
            if ch == ' ' || ch == '\t' {
                pending_space = true;
            } else {
                if pending_space {
                    out.push(' ');
                    pending_space = false;
                }
                out.push(ch);
            }
        }
        out
    }

    let lines: Vec<String> = text
        .replace("\r\n", "\n")
        .split('\n')
        .map(collapse_line)
        .collect();
    let joined = lines.join("\n");
    let mut out = String::with_capacity(joined.len());
    let mut newline_run = 0usize;
    for ch in joined.chars() {
        if ch == '\n' {
            newline_run += 1;
            if newline_run <= 2 {
                out.push('\n');
            }
        } else {
            newline_run = 0;
            out.push(ch);
        }
    }
    out
}

/// The detected document kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DocKind {
    /// Markdown with (potentially) ATX headings and fenced code.
    Markdown,
    /// Unstructured plain text.
    Text,
    /// Source code or other structured text (reserved for AST chunking).
    Code,
}

impl DocKind {
    /// Canonical string stored in the `.kiv` file.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Markdown => "markdown",
            Self::Text => "text",
            Self::Code => "code",
        }
    }
}

/// A single self-contained retrieval unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Chunk {
    /// Position of the chunk inside its document (0-based, dense).
    pub seq: usize,
    /// Chunk text; never empty, never split mid-word or mid-code-block.
    pub content: String,
    /// Heading ancestors, outermost first (e.g. `["Guide", "Setup", "Linux"]`).
    pub hierarchy_path: Vec<String>,
    /// ATX heading level of the owning section (1-6), if any.
    pub heading_level: Option<u8>,
    /// Number of Unicode characters in `content`.
    pub char_len: usize,
    /// Cheap `char_len / 4` token estimate.
    pub token_estimate: usize,
    /// Free-form structured metadata (`kind`, `fenced`, `language`, ...).
    pub metadata: serde_json::Value,
}

/// Tunables shared by all chunker implementations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkerConfig {
    /// Soft maximum chunk size in characters.
    pub max_chars: usize,
    /// Character budget of the tail copied from the previous chunk.
    pub overlap_chars: usize,
    /// Trailing chunks smaller than this are merged into their predecessor.
    pub min_chars: usize,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            max_chars: 1200,
            overlap_chars: 160,
            min_chars: 64,
        }
    }
}

impl ChunkerConfig {
    /// Checks the configuration invariants.
    ///
    /// # Errors
    /// Returns [`ChunkerError::InvalidConfig`] when the values are inconsistent.
    pub fn validate(&self) -> Result<()> {
        if self.max_chars == 0 {
            return Err(
                ChunkerError::InvalidConfig("max_chars must be greater than zero".into()).into(),
            );
        }
        if self.overlap_chars >= self.max_chars {
            return Err(ChunkerError::InvalidConfig(
                "overlap_chars must be smaller than max_chars".into(),
            )
            .into());
        }
        if self.min_chars > self.max_chars {
            return Err(
                ChunkerError::InvalidConfig("min_chars must not exceed max_chars".into()).into(),
            );
        }
        Ok(())
    }
}

/// Segmentation strategy for documents.
pub trait Chunker: Send + Sync {
    /// Splits `text` into ordered chunks. Empty input yields an empty vector.
    ///
    /// # Errors
    /// Returns [`ChunkerError::InvalidConfig`] when the configuration is invalid.
    fn chunk(&self, text: &str) -> Result<Vec<Chunk>>;
}

// ---------------------------------------------------------------------------
// Internal parsing model
// ---------------------------------------------------------------------------

/// An atomic intermediate block: a paragraph or a whole fenced code block.
#[derive(Debug)]
enum Block {
    Text {
        text: String,
    },
    Code {
        text: String,
        language: Option<String>,
    },
}

impl Block {
    fn is_code(&self) -> bool {
        matches!(self, Self::Code { .. })
    }

    /// Stored length of the block once trimmed the way [`Draft`] stores it.
    fn char_len(&self) -> usize {
        match self {
            Self::Text { text } => text.trim().chars().count(),
            Self::Code { text, .. } => text.trim_end().chars().count(),
        }
    }

    fn text(&self) -> &str {
        match self {
            Self::Text { text } | Self::Code { text, .. } => text,
        }
    }
}

/// A heading-delimited region of a document.
#[derive(Debug)]
struct Section {
    path: Vec<String>,
    level: Option<u8>,
    heading_line: Option<String>,
    blocks: Vec<Block>,
}

/// Parses a Markdown document into heading-delimited sections.
///
/// The first section collects any preamble before the first heading. Fenced
/// code blocks (``` and ~~~) are tracked and kept whole; an unterminated fence
/// at EOF is preserved as an atomic code block. Setext headings are treated as
/// plain text (deliberate simplification; ATX is the supported heading form).
fn parse_markdown(text: &str) -> Vec<Section> {
    fn flush_text(sections: &mut [Section], current: &mut Vec<&str>) {
        if current.is_empty() {
            return;
        }
        if let Some(section) = sections.last_mut() {
            section.blocks.push(Block::Text {
                text: current.join("\n"),
            });
        }
        current.clear();
    }

    fn flush_code(sections: &mut [Section], body: &mut Vec<&str>, language: &Option<String>) {
        if let Some(section) = sections.last_mut() {
            section.blocks.push(Block::Code {
                text: body.join("\n"),
                language: language.clone(),
            });
        }
        body.clear();
    }

    let mut sections = vec![Section {
        path: Vec::new(),
        level: None,
        heading_line: None,
        blocks: Vec::new(),
    }];
    let mut stack: Vec<(u8, String)> = Vec::new();
    let mut fence: Option<(u8, usize)> = None;
    let mut fence_language: Option<String> = None;
    let mut fence_body: Vec<&str> = Vec::new();
    let mut current_text: Vec<&str> = Vec::new();

    for line in text.lines() {
        if let Some((fence_char, open_len)) = fence {
            if is_closing_fence(line, fence_char, open_len) {
                fence_body.push(line);
                flush_code(&mut sections, &mut fence_body, &fence_language);
                fence = None;
                fence_language = None;
            } else {
                fence_body.push(line);
            }
            continue;
        }
        if let Some((fence_char, len, language)) = detect_fence(line) {
            flush_text(&mut sections, &mut current_text);
            fence_body.push(line);
            fence = Some((fence_char, len));
            fence_language = language;
            continue;
        }
        if let Some((level, title)) = atx_heading(line) {
            flush_text(&mut sections, &mut current_text);
            while stack.last().is_some_and(|(existing, _)| *existing >= level) {
                stack.pop();
            }
            let mut path: Vec<String> = stack.iter().map(|(_, title)| title.clone()).collect();
            path.push(title.clone());
            stack.push((level, title));
            sections.push(Section {
                path,
                level: Some(level),
                heading_line: Some(line.trim().to_owned()),
                blocks: Vec::new(),
            });
            continue;
        }
        if line.trim().is_empty() {
            flush_text(&mut sections, &mut current_text);
            continue;
        }
        current_text.push(line);
    }

    if fence.is_some() {
        // Unterminated fenced block at EOF: keep it intact and atomic.
        flush_code(&mut sections, &mut fence_body, &fence_language);
    }
    flush_text(&mut sections, &mut current_text);
    sections
}

/// Detects an opening fenced-code line: `(fence_char, fence_len, language)`.
fn detect_fence(line: &str) -> Option<(u8, usize, Option<String>)> {
    let trimmed = line.trim_start();
    let first = *trimmed.as_bytes().first()?;
    if first != b'`' && first != b'~' {
        return None;
    }
    let len = trimmed.bytes().take_while(|&byte| byte == first).count();
    if len < 3 {
        return None;
    }
    let info = &trimmed[len..];
    if first == b'`' && info.contains('`') {
        return None;
    }
    let language = info.split_whitespace().next().map(str::to_lowercase);
    Some((first, len, language))
}

/// Whether `line` closes a fence opened with `fence_char` of `open_len` chars.
fn is_closing_fence(line: &str, fence_char: u8, open_len: usize) -> bool {
    let trimmed = line.trim_start();
    let count = trimmed
        .bytes()
        .take_while(|&byte| byte == fence_char)
        .count();
    count >= open_len && trimmed[count..].trim().is_empty()
}

/// Parses an ATX heading (`#` to `######` followed by whitespace + title).
fn atx_heading(line: &str) -> Option<(u8, String)> {
    let stripped = line.trim_start();
    let hashes = stripped.bytes().take_while(|&byte| byte == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = &stripped[hashes..];
    match rest.chars().next() {
        Some(' ') | Some('\t') => {}
        _ => return None,
    }
    let mut title = rest.trim().trim_end_matches('#').trim().to_string();
    if title.is_empty() {
        return None;
    }
    if title.chars().count() > MAX_HEADING_TITLE_CHARS {
        title = title.chars().take(MAX_HEADING_TITLE_CHARS).collect();
    }
    Some((hashes as u8, title))
}

/// Splits plain text into paragraph [`Block`]s on blank lines.
fn paragraph_blocks(text: &str) -> Vec<Block> {
    let mut blocks = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            if !current.is_empty() {
                blocks.push(Block::Text {
                    text: current.join("\n"),
                });
                current.clear();
            }
        } else {
            current.push(line);
        }
    }
    if !current.is_empty() {
        blocks.push(Block::Text {
            text: current.join("\n"),
        });
    }
    blocks
}

// ---------------------------------------------------------------------------
// Lossless boundary-aligned splitting
// ---------------------------------------------------------------------------

/// Splits `text` into byte ranges that exactly partition it (`ranges[0].start
/// == 0`, each next range starts where the previous ends, last range ends at
/// `text.len()`), with every range trimmed-length `<= max_chars` except ranges
/// covering a single "word" longer than `max_chars`.
///
/// Cut points prefer the latest sentence terminator (`.`, `!`, `?`, newline)
/// or whitespace boundary inside the budget; a "word" longer than the budget
/// is emitted whole (never split mid-word).
fn split_text_ranges(text: &str, max_chars: usize) -> Vec<std::ops::Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < text.len() {
        let rest = &text[start..];
        if rest.chars().count() <= max_chars {
            ranges.push(start..text.len());
            break;
        }
        let mut cut_term: Option<usize> = None;
        let mut cut_ws: Option<usize> = None;
        for (seen, (index, ch)) in rest.char_indices().enumerate() {
            if seen == max_chars {
                break;
            }
            let after = index + ch.len_utf8();
            if ch == '\n' || ch == '.' || ch == '!' || ch == '?' {
                cut_term = Some(after);
            } else if ch.is_whitespace() {
                cut_ws = Some(after);
            }
        }
        let cut = [cut_term, cut_ws]
            .into_iter()
            .flatten()
            .max()
            .unwrap_or_else(|| match rest.find(char::is_whitespace) {
                Some(pos) => pos + rest[pos..].chars().next().map_or(1, char::len_utf8),
                None => rest.len(),
            });
        // Guarantee forward progress even on pathological inputs.
        let cut = cut.max(rest.chars().next().map_or(1, char::len_utf8));
        ranges.push(start..start + cut);
        start += cut;
    }
    ranges
}

/// Returns the longest suffix of `prev` that is a clean word-boundary-aligned
/// tail of at most `budget` characters, suitable to be prepended to the next
/// chunk. Never returns the whole of `prev`.
fn overlap_tail(prev: &str, budget: usize) -> &str {
    if budget == 0 {
        return "";
    }
    let total = prev.chars().count();
    if total < 2 {
        return "";
    }
    let take = budget.min(total - 1);
    let start = total - take;
    let window = prev
        .char_indices()
        .nth(start)
        .map_or(prev, |(index, _)| &prev[index..]);
    let mut indices = window.char_indices();
    while let Some((_index, ch)) = indices.next() {
        if ch.is_whitespace() {
            return match indices.next() {
                Some((after, _)) => &window[after..],
                None => "",
            };
        }
    }
    window
}

// ---------------------------------------------------------------------------
// Packing
// ---------------------------------------------------------------------------

/// A chunk under construction.
#[derive(Debug)]
struct Draft {
    pieces: Vec<String>,
    has_code: bool,
    language: Option<String>,
    oversized: bool,
    overlapped: bool,
    first_is_code: bool,
    last_is_text: bool,
    open: bool,
}

impl Draft {
    fn from_block(block: &Block) -> Self {
        match block {
            Block::Text { text } => Self {
                pieces: vec![text.trim().to_owned()],
                has_code: false,
                language: None,
                oversized: false,
                overlapped: false,
                first_is_code: false,
                last_is_text: true,
                open: true,
            },
            Block::Code { text, language } => Self {
                pieces: vec![text.trim_end().to_owned()],
                has_code: true,
                language: language.clone(),
                oversized: false,
                overlapped: false,
                first_is_code: true,
                last_is_text: false,
                open: true,
            },
        }
    }

    fn from_text(piece: &str) -> Self {
        Self {
            pieces: vec![piece.to_owned()],
            has_code: false,
            language: None,
            oversized: false,
            overlapped: false,
            first_is_code: false,
            last_is_text: true,
            open: true,
        }
    }

    fn push_block(&mut self, block: &Block) {
        match block {
            Block::Text { text } => {
                self.pieces.push(text.trim().to_owned());
                self.last_is_text = true;
            }
            Block::Code { text, language } => {
                self.pieces.push(text.trim_end().to_owned());
                self.has_code = true;
                self.last_is_text = false;
                if self.language.is_none() {
                    self.language = language.clone();
                }
            }
        }
    }

    fn joined(&self) -> String {
        self.pieces.join("\n\n")
    }

    /// Length of [`Self::joined`] without materializing it.
    fn joined_len(&self) -> usize {
        self.pieces
            .iter()
            .map(|piece| piece.chars().count())
            .sum::<usize>()
            + self.pieces.len().saturating_sub(1) * 2
    }
}

/// Prepends a word-boundary-aligned tail of the previous chunk, sized so the
/// resulting chunk never exceeds `max_chars`.
fn apply_overlap(draft: &mut Draft, drafts: &[Draft], config: &ChunkerConfig) {
    let Some(previous) = drafts.last() else {
        return;
    };
    if draft.first_is_code || !previous.last_is_text {
        return;
    }
    let headroom = config.max_chars.saturating_sub(draft.joined_len());
    let budget = config.overlap_chars.min(headroom);
    if budget == 0 {
        return;
    }
    let joined = previous.joined();
    let tail = overlap_tail(&joined, budget);
    if tail.is_empty() {
        return;
    }
    draft.pieces.insert(0, tail.to_owned());
    draft.overlapped = true;
}

/// Packs a section's blocks into chunks under `config`, then finalizes them.
fn pack_section(section: &Section, config: &ChunkerConfig, kind: DocKind) -> Vec<Chunk> {
    let mut drafts: Vec<Draft> = Vec::new();

    for block in &section.blocks {
        let block_len = block.char_len();
        let fits = matches!(
            drafts.last(),
            Some(draft) if draft.open && draft.joined_len() + 2 + block_len <= config.max_chars
        );
        if fits {
            if let Some(draft) = drafts.last_mut() {
                draft.push_block(block);
            }
            continue;
        }
        if let Some(draft) = drafts.last_mut() {
            draft.open = false;
        }

        if block_len <= config.max_chars {
            let mut draft = Draft::from_block(block);
            apply_overlap(&mut draft, &drafts, config);
            drafts.push(draft);
        } else if block.is_code() {
            // Atomic: an oversized code block becomes one flagged chunk.
            let mut draft = Draft::from_block(block);
            draft.oversized = true;
            draft.open = false;
            drafts.push(draft);
        } else {
            // Oversized text: split on boundaries; keep the last piece open so
            // subsequent blocks can still pack onto it.
            let text = block.text();
            let budget = config.max_chars.saturating_sub(config.overlap_chars).max(1);
            let pieces: Vec<&str> = split_text_ranges(text, budget)
                .iter()
                .filter_map(|range| {
                    let piece = text[range.clone()].trim();
                    if piece.is_empty() { None } else { Some(piece) }
                })
                .collect();
            let count = pieces.len();
            for (index, piece) in pieces.iter().enumerate() {
                let mut draft = Draft::from_text(piece);
                if piece.chars().count() > config.max_chars {
                    draft.oversized = true;
                }
                if index > 0 {
                    apply_overlap(&mut draft, &drafts, config);
                }
                draft.open = index + 1 < count;
                drafts.push(draft);
            }
        }
    }
    if let Some(draft) = drafts.last_mut() {
        draft.open = false;
    }
    finalize(section, drafts, config, kind)
}

/// Turns drafts into final [`Chunk`]s: prefixes the section heading, computes
/// lengths/metadata and merges an undersized trailing chunk.
fn finalize(
    section: &Section,
    drafts: Vec<Draft>,
    config: &ChunkerConfig,
    kind: DocKind,
) -> Vec<Chunk> {
    fn draft_metadata(kind: DocKind, draft: &Draft) -> serde_json::Value {
        let mut value = serde_json::json!({ "kind": kind.as_str() });
        if let Some(object) = value.as_object_mut() {
            if draft.has_code {
                object.insert("fenced".into(), serde_json::Value::Bool(true));
            }
            if let Some(language) = &draft.language {
                object.insert(
                    "language".into(),
                    serde_json::Value::String(language.clone()),
                );
            }
            if draft.oversized {
                object.insert("oversized".into(), serde_json::Value::Bool(true));
            }
            if draft.overlapped {
                object.insert("overlap".into(), serde_json::Value::Bool(true));
            }
        }
        value
    }

    fn merge_metadata(base: &mut serde_json::Value, extra: &serde_json::Value) {
        if let (Some(base_object), Some(extra_object)) = (base.as_object_mut(), extra.as_object()) {
            for (key, value) in extra_object {
                base_object.insert(key.clone(), value.clone());
            }
        }
    }

    let mut chunks: Vec<Chunk> = Vec::with_capacity(drafts.len());
    let mut first = true;
    for draft in &drafts {
        let joined = draft.joined();
        if joined.trim().is_empty() {
            continue;
        }
        let body = if first {
            first = false;
            match &section.heading_line {
                Some(heading) => format!("{heading}\n\n{joined}"),
                None => joined,
            }
        } else {
            joined
        };
        let content = body.trim_end().to_owned();
        let char_len = content.chars().count();
        chunks.push(Chunk {
            seq: 0,
            content,
            hierarchy_path: section.path.clone(),
            heading_level: section.level,
            char_len,
            token_estimate: estimate_tokens(char_len),
            metadata: draft_metadata(kind, draft),
        });
    }

    // Merge a trailing chunk that is too small into its predecessor.
    if chunks.len() > 1
        && chunks
            .last()
            .is_some_and(|chunk| chunk.char_len < config.min_chars)
        && let Some(last) = chunks.pop()
    {
        let merged = match chunks.last_mut() {
            Some(previous) if previous.char_len + 2 + last.char_len <= config.max_chars => {
                previous.content.push_str("\n\n");
                previous.content.push_str(&last.content);
                previous.char_len = previous.content.chars().count();
                previous.token_estimate = estimate_tokens(previous.char_len);
                merge_metadata(&mut previous.metadata, &last.metadata);
                true
            }
            _ => false,
        };
        if !merged {
            chunks.push(last);
        }
    }
    chunks
}

/// Cheap `chars / 4` token estimate, minimum 1.
fn estimate_tokens(char_len: usize) -> usize {
    ((char_len as f64 / CHARS_PER_TOKEN).ceil().max(1.0)) as usize
}

// ---------------------------------------------------------------------------
// Public chunker implementations
// ---------------------------------------------------------------------------

/// Chunks Markdown, preserving heading hierarchy and keeping fenced code
/// blocks atomic.
#[derive(Debug, Clone)]
pub struct MarkdownChunker {
    config: ChunkerConfig,
}

impl MarkdownChunker {
    /// Creates a chunker with [`ChunkerConfig::default`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: ChunkerConfig::default(),
        }
    }

    /// Creates a chunker with an explicit configuration.
    #[must_use]
    pub fn with_config(config: ChunkerConfig) -> Self {
        Self { config }
    }
}

impl Default for MarkdownChunker {
    fn default() -> Self {
        Self::new()
    }
}

impl Chunker for MarkdownChunker {
    fn chunk(&self, text: &str) -> Result<Vec<Chunk>> {
        self.config.validate()?;
        let text = normalize_chunk_text(text);
        let mut chunks = Vec::new();
        for section in parse_markdown(&text) {
            if section.blocks.is_empty() {
                // Heading-only section (end of document, or two adjacent
                // headings): keep the heading text — content is never lost.
                if let Some(heading) = &section.heading_line {
                    let char_len = heading.chars().count();
                    chunks.push(Chunk {
                        seq: 0,
                        content: heading.clone(),
                        hierarchy_path: section.path.clone(),
                        heading_level: section.level,
                        char_len,
                        token_estimate: estimate_tokens(char_len),
                        metadata: serde_json::json!({ "kind": DocKind::Markdown.as_str() }),
                    });
                }
                continue;
            }
            chunks.extend(pack_section(&section, &self.config, DocKind::Markdown));
        }
        for (index, chunk) in chunks.iter_mut().enumerate() {
            chunk.seq = index;
        }
        Ok(chunks)
    }
}

/// Chunks plain text on paragraph boundaries with size/overlap guarantees.
#[derive(Debug, Clone)]
pub struct TextChunker {
    config: ChunkerConfig,
}

impl TextChunker {
    /// Creates a chunker with [`ChunkerConfig::default`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: ChunkerConfig::default(),
        }
    }

    /// Creates a chunker with an explicit configuration.
    #[must_use]
    pub fn with_config(config: ChunkerConfig) -> Self {
        Self { config }
    }
}

impl Default for TextChunker {
    fn default() -> Self {
        Self::new()
    }
}

/// Packs one implicit section (no headings) into chunks.
fn chunk_single_section(
    blocks: Vec<Block>,
    config: &ChunkerConfig,
    kind: DocKind,
) -> Result<Vec<Chunk>> {
    config.validate()?;
    let section = Section {
        path: Vec::new(),
        level: None,
        heading_line: None,
        blocks,
    };
    let mut chunks = if section.blocks.is_empty() {
        Vec::new()
    } else {
        pack_section(&section, config, kind)
    };
    for (index, chunk) in chunks.iter_mut().enumerate() {
        chunk.seq = index;
    }
    Ok(chunks)
}

impl Chunker for TextChunker {
    fn chunk(&self, text: &str) -> Result<Vec<Chunk>> {
        let text = normalize_chunk_text(text);
        chunk_single_section(paragraph_blocks(&text), &self.config, DocKind::Text)
    }
}

/// Chunks source code at top-level item boundaries (functions, types,
/// classes, imports). Oversized items fall back to the shared text splitting
/// machinery, which never splits mid-word. Comments and attributes directly
/// above an item stay attached to it.
#[derive(Debug, Clone)]
pub struct CodeChunker {
    config: ChunkerConfig,
    language: Option<String>,
}

impl CodeChunker {
    /// Creates a code chunker with [`ChunkerConfig::default`] and no explicit
    /// language (generic brace-based boundaries).
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: ChunkerConfig::default(),
            language: None,
        }
    }

    /// Creates a code chunker with an explicit configuration.
    #[must_use]
    pub fn with_config(config: ChunkerConfig) -> Self {
        Self {
            config,
            language: None,
        }
    }

    /// Creates a code chunker with an explicit configuration and language
    /// name (e.g. `"rust"`, `"python"`), enabling per-language boundaries.
    #[must_use]
    pub fn with_language(config: ChunkerConfig, language: Option<&str>) -> Self {
        Self {
            config,
            language: language.map(str::to_owned),
        }
    }
}

impl Default for CodeChunker {
    fn default() -> Self {
        Self::new()
    }
}

impl Chunker for CodeChunker {
    fn chunk(&self, text: &str) -> Result<Vec<Chunk>> {
        let text = normalize_chunk_text(text);
        let mut chunks = chunk_single_section(
            code_blocks(&text, self.language.as_deref()),
            &self.config,
            DocKind::Code,
        )?;
        if let Some(language) = &self.language {
            for chunk in &mut chunks {
                if let Some(object) = chunk.metadata.as_object_mut() {
                    object.insert(
                        "language".into(),
                        serde_json::Value::String(language.clone()),
                    );
                }
            }
        }
        Ok(chunks)
    }
}

/// Splits source text into top-level item [`Block`]s.
fn code_blocks(text: &str, language: Option<&str>) -> Vec<Block> {
    let mut blocks: Vec<Block> = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    let mut previous = "";
    for line in text.lines() {
        if is_top_level_boundary(line, previous, language) {
            // Attach the trailing comment/attribute/blank run to the new item.
            let keep = current.len() - trailing_non_code_len(&current, language);
            if keep > 0 {
                let text = current[..keep].join("\n");
                if !text.trim().is_empty() {
                    blocks.push(Block::Text { text });
                }
            }
            let carried: Vec<&str> = current[keep..].to_vec();
            current.clear();
            current.extend(carried);
        }
        current.push(line);
        previous = line;
    }
    let text = current.join("\n");
    if !text.trim().is_empty() {
        blocks.push(Block::Text { text });
    }
    blocks
}

/// Number of trailing comment/attribute/blank lines in `lines`.
fn trailing_non_code_len(lines: &[&str], language: Option<&str>) -> usize {
    let mut count = 0usize;
    for line in lines.iter().rev() {
        let trimmed = line.trim_start();
        if trimmed.is_empty() || is_comment_prefix(trimmed, language) {
            count += 1;
        } else {
            break;
        }
    }
    count
}

fn is_comment_prefix(trimmed: &str, language: Option<&str>) -> bool {
    match language {
        Some("rust") => {
            trimmed.starts_with("//") || trimmed.starts_with("#[") || trimmed.starts_with("#![")
        }
        Some("python") | Some("ruby") | Some("shell") => trimmed.starts_with('#'),
        Some("go") | Some("java") | Some("csharp") | Some("typescript") | Some("javascript") => {
            trimmed.starts_with("//") || trimmed.starts_with("/*")
        }
        Some("c") | Some("cpp") => {
            trimmed.starts_with("//") || trimmed.starts_with("/*") || trimmed.starts_with('#')
        }
        _ => trimmed.starts_with("//") || trimmed.starts_with('#'),
    }
}

/// Whether `line` starts a new top-level item, given `language` and the
/// `previous` line (used by the generic brace heuristic). Only unindented,
/// non-blank lines can be boundaries.
fn is_top_level_boundary(line: &str, previous: &str, language: Option<&str>) -> bool {
    if line.is_empty() || line.starts_with(' ') || line.starts_with('\t') {
        return false;
    }
    let trimmed = line.trim_end();
    if trimmed.is_empty() {
        return false;
    }
    // Closing braces belong to the item they close; they never open one.
    if trimmed.starts_with('}') {
        return false;
    }
    let previous_trimmed = previous.trim_end();
    match language {
        Some("rust") => starts_with_any(
            trimmed,
            &[
                "fn ",
                "pub fn ",
                "struct ",
                "pub struct ",
                "enum ",
                "pub enum ",
                "impl ",
                "trait ",
                "pub trait ",
                "mod ",
                "pub mod ",
                "type ",
                "pub type ",
                "use ",
                "pub use ",
                "macro_rules!",
                "const ",
                "pub const ",
                "static ",
                "pub static ",
                "extern ",
                "union ",
            ],
        ),
        Some("python") => starts_with_any(trimmed, &["def ", "async def ", "class ", "@"]),
        Some("typescript") | Some("javascript") => starts_with_any(
            trimmed,
            &[
                "function ",
                "async function ",
                "class ",
                "export ",
                "import ",
                "const ",
                "let ",
                "var ",
                "interface ",
                "type ",
                "enum ",
                "namespace ",
                "abstract ",
                "declare ",
            ],
        ),
        Some("go") => starts_with_any(
            trimmed,
            &["func ", "type ", "var ", "const ", "package ", "import "],
        ),
        Some("java") | Some("csharp") => starts_with_any(
            trimmed,
            &[
                "public ",
                "private ",
                "protected ",
                "class ",
                "interface ",
                "enum ",
                "static ",
                "record ",
                "sealed ",
                "namespace ",
                "using ",
                "import ",
                "package ",
            ],
        ),
        Some("c") | Some("cpp") => {
            starts_with_any(
                trimmed,
                &[
                    "#include",
                    "#define",
                    "#pragma",
                    "typedef ",
                    "struct ",
                    "class ",
                    "enum ",
                    "namespace ",
                    "template ",
                    "union ",
                ],
            ) || matches!(previous_trimmed.chars().last(), Some('}') | Some(';'))
        }
        Some("ruby") | Some("shell") => {
            starts_with_any(trimmed, &["def ", "class ", "module ", "function "])
        }
        _ => matches!(previous_trimmed.chars().last(), Some('}') | Some(';')),
    }
}

fn starts_with_any(line: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|prefix| line.starts_with(prefix))
}

/// Detects the document kind and dispatches to the matching chunker.
#[derive(Debug, Clone)]
pub struct AutoChunker {
    config: ChunkerConfig,
}
impl AutoChunker {
    /// Creates an auto chunker with an explicit configuration.
    #[must_use]
    pub fn new(config: ChunkerConfig) -> Self {
        Self { config }
    }

    /// Heuristic document-kind detection: Markdown if the first 200 lines
    /// contain an ATX heading or a fenced code marker, plain text otherwise.
    #[must_use]
    pub fn detect_kind(text: &str) -> DocKind {
        for (inspected, line) in text.lines().enumerate() {
            if inspected >= 200 {
                break;
            }
            let trimmed = line.trim_start();
            if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
                return DocKind::Markdown;
            }
            if atx_heading(line).is_some() {
                return DocKind::Markdown;
            }
        }
        DocKind::Text
    }
}

impl Default for AutoChunker {
    fn default() -> Self {
        Self::new(ChunkerConfig::default())
    }
}

impl Chunker for AutoChunker {
    fn chunk(&self, text: &str) -> Result<Vec<Chunk>> {
        match Self::detect_kind(text) {
            DocKind::Markdown => MarkdownChunker::with_config(self.config.clone()).chunk(text),
            _ => TextChunker::with_config(self.config.clone()).chunk(text),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expect_ok<T, E: std::fmt::Debug>(result: std::result::Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(err) => panic!("expected success, got: {err:?}"),
        }
    }

    #[test]
    fn empty_and_whitespace_yield_no_chunks() {
        assert!(expect_ok(TextChunker::new().chunk("")).is_empty());
        assert!(expect_ok(TextChunker::new().chunk("   \n\n  \t ")).is_empty());
        assert!(expect_ok(MarkdownChunker::new().chunk("")).is_empty());
    }

    #[test]
    fn short_document_is_a_single_chunk() {
        let chunks = expect_ok(TextChunker::new().chunk("Hello world"));
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].seq, 0);
        assert_eq!(chunks[0].content, "Hello world");
        assert!(chunks[0].hierarchy_path.is_empty());
        assert!(chunks[0].token_estimate >= 1);
    }

    #[test]
    fn normalization_preserves_line_structure_and_collapses_excess_whitespace() {
        let input = "Intro   with\tspaces\nline two\n\npara two\n\n\n\n# Table\n| a   b | c |\n| --- | --- |\n```rust\nfn main() {\n    let    x = 1;\n}\n```";
        let normalized = normalize_chunk_text(input);
        assert!(normalized.contains("Intro with spaces\nline two\n\npara two\n\n# Table"));
        assert!(
            !normalized.contains("\n\n\n"),
            "3+ newlines must collapse: {normalized:?}"
        );
        assert!(normalized.contains("| a b | c |"));
        assert!(
            normalized.contains("fn main() {\n    let x = 1;\n}"),
            "leading code indentation must survive: {normalized:?}"
        );
    }

    #[test]
    fn chunks_keep_markdown_tables_and_code_lines() {
        let doc = "# Guide\nline one\nline two\n\n| a | b |\n| --- | --- |\n\n```rust\nfn f() {\n    let x = 1;\n}\n```\n";
        let chunks = expect_ok(MarkdownChunker::new().chunk(doc));
        let combined: String = chunks
            .iter()
            .map(|chunk| chunk.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(combined.contains("line one\nline two"));
        assert!(combined.contains("| a | b |\n| --- | --- |"));
        assert!(combined.contains("fn f() {\n    let x = 1;\n}"));
    }

    #[test]
    fn markdown_hierarchy_paths_are_preserved() {
        let doc = "# Guide\nintro text\n\n## Setup\nsetup text\n\n### Linux\nlinux text\n\n### Windows\nwindows text\n\n## Usage\nusage text\n";
        let chunks = expect_ok(MarkdownChunker::new().chunk(doc));
        let paths: Vec<Vec<String>> = chunks
            .iter()
            .map(|chunk| chunk.hierarchy_path.clone())
            .collect();
        assert_eq!(
            paths,
            vec![
                vec!["Guide".to_string()],
                vec!["Guide".to_string(), "Setup".to_string()],
                vec![
                    "Guide".to_string(),
                    "Setup".to_string(),
                    "Linux".to_string()
                ],
                vec![
                    "Guide".to_string(),
                    "Setup".to_string(),
                    "Windows".to_string()
                ],
                vec!["Guide".to_string(), "Usage".to_string()],
            ]
        );
        let levels: Vec<Option<u8>> = chunks.iter().map(|chunk| chunk.heading_level).collect();
        assert_eq!(levels, vec![Some(1), Some(2), Some(3), Some(3), Some(2)]);
        for (index, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.seq, index);
        }
    }

    #[test]
    fn hash_without_space_is_not_a_heading() {
        let chunks = expect_ok(MarkdownChunker::new().chunk("#tag without space\nbody"));
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].hierarchy_path.is_empty());
        assert_eq!(chunks[0].heading_level, None);
    }

    #[test]
    fn trailing_heading_only_section_is_preserved() {
        // Regression (found by proptest): a document ending with a heading
        // used to lose the heading text entirely.
        let chunks = expect_ok(MarkdownChunker::new().chunk("# Guide\nbody\n\n# Trailing"));
        let combined: String = chunks
            .iter()
            .map(|c| c.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(combined.contains("# Trailing"), "got: {combined}");
        let last = chunks.last().expect("non-empty");
        assert_eq!(last.hierarchy_path, vec!["Trailing".to_string()]);
    }

    #[test]
    fn adjacent_headings_are_preserved() {
        let chunks = expect_ok(MarkdownChunker::new().chunk("# A\n## B\ncontent of b"));
        let combined: String = chunks
            .iter()
            .map(|c| c.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(combined.contains("# A"));
        assert!(combined.contains("## B"));
        assert!(combined.contains("content of b"));
    }

    #[test]
    fn config_validation_rejects_bad_overlap() {
        let config = ChunkerConfig {
            max_chars: 100,
            overlap_chars: 100,
            min_chars: 10,
        };
        assert!(config.validate().is_err());
        let config = ChunkerConfig {
            max_chars: 0,
            overlap_chars: 0,
            min_chars: 0,
        };
        assert!(config.validate().is_err());
        let config = ChunkerConfig {
            max_chars: 100,
            overlap_chars: 10,
            min_chars: 200,
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn text_chunks_respect_max_chars() {
        let config = ChunkerConfig {
            max_chars: 120,
            overlap_chars: 40,
            min_chars: 20,
        };
        let mut doc = String::new();
        for paragraph in 0..24 {
            for word in 0..12 {
                doc.push_str(&format!("w{paragraph}x{word} "));
            }
            doc.push_str("\n\n");
        }
        let chunks = expect_ok(TextChunker::with_config(config).chunk(&doc));
        assert!(chunks.len() > 2);
        for chunk in &chunks {
            assert!(
                chunk.char_len <= 120,
                "chunk {} exceeded budget: {}",
                chunk.seq,
                chunk.char_len
            );
        }
    }

    #[test]
    fn fenced_code_blocks_stay_atomic() {
        let mut code = String::from("```rust\nfn main() {\n");
        for line in 0..40 {
            code.push_str(&format!(
                "    let value_{line} = {line} + 1; // padding line\n"
            ));
        }
        code.push_str("}\n```\n");
        let doc = format!("# Demo\nintro paragraph\n\n{code}\ntrailing paragraph\n");
        let config = ChunkerConfig {
            max_chars: 200,
            overlap_chars: 0,
            min_chars: 10,
        };
        let chunks = expect_ok(MarkdownChunker::with_config(config).chunk(&doc));
        let first_line = "    let value_0 = 0 + 1;";
        let last_line = "    let value_39 = 39 + 1;";
        let code_chunks: Vec<&Chunk> = chunks
            .iter()
            .filter(|chunk| chunk.content.contains(first_line))
            .collect();
        assert_eq!(
            code_chunks.len(),
            1,
            "code block must live in exactly one chunk"
        );
        assert!(
            code_chunks[0].content.contains(last_line),
            "code block must not be split"
        );
        assert_eq!(
            code_chunks[0].metadata["fenced"],
            serde_json::Value::Bool(true)
        );
        assert_eq!(
            code_chunks[0].metadata["language"],
            serde_json::Value::String("rust".into())
        );
        assert_eq!(
            code_chunks[0].metadata["oversized"],
            serde_json::Value::Bool(true)
        );
        // No other chunk may contain a stray fence from the same block.
        for chunk in &chunks {
            if chunk.content.contains("```") {
                assert!(
                    chunk.content.contains(first_line),
                    "stray fence outside the code chunk"
                );
            }
        }
    }

    #[test]
    fn unterminated_code_block_is_kept_atomic() {
        let doc = "# Doc\n\n```python\nprint('never closed')\n";
        let chunks = expect_ok(MarkdownChunker::new().chunk(doc));
        assert_eq!(
            chunks.len(),
            1,
            "heading section contains only the code block"
        );
        assert_eq!(
            chunks[0].metadata["language"],
            serde_json::Value::String("python".into())
        );
        assert!(chunks[0].content.contains("print('never closed')"));
    }

    #[test]
    fn split_ranges_partition_text_and_never_cross_words() {
        let mut text = String::new();
        for word in 0..80 {
            text.push_str(&format!("word{word} "));
        }
        text.push_str("tail");
        let ranges = split_text_ranges(&text, 10);
        assert_eq!(ranges.first().map(|range| range.start), Some(0));
        assert_eq!(ranges.last().map(|range| range.end), Some(text.len()));
        for pair in ranges.windows(2) {
            assert_eq!(pair[0].end, pair[1].start, "ranges must partition the text");
            let boundary_byte = pair[1].start;
            let prev_last = text.as_bytes()[pair[0].end - 1];
            let next_first = text.as_bytes()[boundary_byte];
            let prev_ends_ws = prev_last == b' ' || prev_last == b'\n' || prev_last == b'\t';
            let next_starts_ws = next_first == b' ' || next_first == b'\n' || next_first == b'\t';
            assert!(
                prev_ends_ws || next_starts_ws,
                "boundary between {:?} and {:?} splits a word",
                &text[pair[0].clone()],
                &text[pair[1].clone()]
            );
        }
        for range in &ranges {
            assert!(text[range.clone()].trim().chars().count() <= 10);
        }
    }

    #[test]
    fn single_mega_word_is_atomic_and_flagged() {
        let word = "x".repeat(500);
        let config = ChunkerConfig {
            max_chars: 100,
            overlap_chars: 10,
            min_chars: 10,
        };
        let chunks = expect_ok(TextChunker::with_config(config).chunk(&word));
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].content, word);
        assert_eq!(
            chunks[0].metadata["oversized"],
            serde_json::Value::Bool(true)
        );
    }

    #[test]
    fn consecutive_text_chunks_share_overlap() {
        let config = ChunkerConfig {
            max_chars: 200,
            overlap_chars: 60,
            min_chars: 10,
        };
        let mut doc = String::new();
        for paragraph in 0..12 {
            for word in 0..10 {
                doc.push_str(&format!("alpha{paragraph}beta{word}gamma "));
            }
            doc.push_str("\n\n");
        }
        let chunks = expect_ok(TextChunker::with_config(config).chunk(&doc));
        assert!(chunks.len() > 2);

        fn chars(value: &str) -> Vec<char> {
            value.chars().collect()
        }
        for pair in chunks.windows(2) {
            let previous = chars(&pair[0].content);
            let next = chars(&pair[1].content);
            let max_k = previous.len().min(next.len()).min(60);
            let mut shared = 0usize;
            for k in (1..=max_k).rev() {
                if previous[previous.len() - k..] == next[..k] {
                    shared = k;
                    break;
                }
            }
            assert!(
                shared >= 10,
                "no overlap between chunks {} and {}",
                pair[0].seq,
                pair[1].seq
            );
            assert_eq!(pair[1].metadata["overlap"], serde_json::Value::Bool(true));
        }
    }

    #[test]
    fn big_section_keeps_hierarchy_on_every_chunk() {
        let mut doc = String::from("# Title\n\n");
        for paragraph in 0..30 {
            for word in 0..8 {
                doc.push_str(&format!("p{paragraph}w{word} "));
            }
            doc.push_str("\n\n");
        }
        let config = ChunkerConfig {
            max_chars: 300,
            overlap_chars: 40,
            min_chars: 20,
        };
        let chunks = expect_ok(MarkdownChunker::with_config(config).chunk(&doc));
        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert_eq!(chunk.hierarchy_path, vec!["Title".to_string()]);
            assert_eq!(chunk.heading_level, Some(1));
        }
    }

    #[test]
    fn text_chunker_preserves_paragraph_content() {
        let doc = "first paragraph alpha\nspanning two lines\n\nsecond paragraph beta\n\nthird paragraph gamma delta";
        let chunks = expect_ok(TextChunker::new().chunk(doc));
        let combined: String = chunks
            .iter()
            .map(|chunk| chunk.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(combined.contains("first paragraph alpha"));
        assert!(combined.contains("second paragraph beta"));
        assert!(combined.contains("third paragraph gamma delta"));
    }

    #[test]
    fn auto_chunker_detects_markdown_and_text() {
        assert_eq!(AutoChunker::detect_kind("# Title\nbody"), DocKind::Markdown);
        assert_eq!(
            AutoChunker::detect_kind("plain text\nno markdown"),
            DocKind::Text
        );
        assert_eq!(
            AutoChunker::detect_kind("```\nfenced\n```"),
            DocKind::Markdown
        );
        let chunks = expect_ok(AutoChunker::default().chunk("# Title\nbody text"));
        assert_eq!(
            chunks[0].metadata["kind"],
            serde_json::Value::String("markdown".into())
        );
        let chunks = expect_ok(AutoChunker::default().chunk("plain body text"));
        assert_eq!(
            chunks[0].metadata["kind"],
            serde_json::Value::String("text".into())
        );
    }

    #[test]
    fn trailing_tiny_chunk_is_merged() {
        let config = ChunkerConfig {
            max_chars: 500,
            overlap_chars: 0,
            min_chars: 80,
        };
        let mut doc = String::new();
        for word in 0..40 {
            doc.push_str(&format!("w{word} "));
        }
        doc.push_str("\n\ntiny");
        let chunks = expect_ok(TextChunker::with_config(config).chunk(&doc));
        assert_eq!(
            chunks.len(),
            1,
            "tiny trailing chunk should merge into the first"
        );
        assert!(chunks[0].content.ends_with("tiny"));
    }

    #[test]
    fn code_chunker_splits_rust_items_and_keeps_docs_attached() {
        let source = "use std::collections::HashMap;\n\n/// Docs for alpha\nfn alpha() {\n    let padding_alpha_1 = 1; let padding_alpha_2 = 2; let padding_alpha_3 = 3; // pad\n}\n\nstruct Beta {\n    field: u32,\n    other: String, extra: u8, more: i64, another: usize, // pad pad pad\n}\n\nfn gamma() {\n    let padding_gamma_1 = 1; let padding_gamma_2 = 2; let padding_gamma_3 = 3; // pad\n}\n";
        let config = ChunkerConfig {
            max_chars: 120,
            overlap_chars: 0,
            min_chars: 10,
        };
        let chunks = expect_ok(CodeChunker::with_language(config, Some("rust")).chunk(source));
        assert_eq!(
            chunks.len(),
            4,
            "use / alpha / beta / gamma chunks: {chunks:?}"
        );
        assert!(
            chunks[0]
                .content
                .starts_with("use std::collections::HashMap;")
        );
        assert!(
            chunks[1].content.contains("/// Docs for alpha")
                && chunks[1].content.contains("fn alpha()"),
            "doc comments must stay attached to their item"
        );
        assert!(chunks[2].content.contains("struct Beta"));
        assert!(
            !chunks[2].content.contains("fn gamma()"),
            "gamma must not glue onto beta"
        );
        assert!(chunks[3].content.contains("fn gamma()"));
        for chunk in &chunks {
            assert_eq!(
                chunk.metadata["kind"],
                serde_json::Value::String("code".into())
            );
            assert_eq!(
                chunk.metadata["language"],
                serde_json::Value::String("rust".into())
            );
        }
    }

    #[test]
    fn code_chunker_keeps_indented_methods_with_their_class() {
        let source = "class A:\n    def one(self):\n        pass\n\ndef top():\n    pass\n";
        let config = ChunkerConfig {
            max_chars: 40,
            overlap_chars: 0,
            min_chars: 0,
        };
        let chunks = expect_ok(CodeChunker::with_language(config, Some("python")).chunk(source));
        assert_eq!(
            chunks.len(),
            2,
            "class and top-level fn must separate: {chunks:?}"
        );
        assert!(
            chunks[0].content.contains("class A:") && chunks[0].content.contains("def one(self):"),
            "indented methods belong to the class block"
        );
        assert!(chunks[1].content.contains("def top():"));
        assert_eq!(
            chunks[1].metadata["language"],
            serde_json::Value::String("python".into())
        );
    }

    #[test]
    fn code_chunker_falls_back_to_generic_brace_boundaries() {
        let source = "function a() {\n  x();\n}\nfunction b() {\n  y();\n}\n";
        let config = ChunkerConfig {
            max_chars: 40,
            overlap_chars: 0,
            min_chars: 0,
        };
        let chunks = expect_ok(CodeChunker::with_config(config).chunk(source));
        assert_eq!(
            chunks.len(),
            2,
            "generic rule splits after closing braces: {chunks:?}"
        );
        assert!(chunks[0].content.contains("function a()"));
        assert!(chunks[1].content.contains("function b()"));
    }

    #[test]
    fn oversized_function_splits_at_word_boundaries() {
        let mut source = String::from("/// A big function\nfn big() {\n");
        for line in 0..60 {
            source.push_str(&format!(
                "    let padded_value_{line} = {line} + 1; // filler\n"
            ));
        }
        source.push_str("}\n\nfn small() {}\n");
        let config = ChunkerConfig {
            max_chars: 200,
            overlap_chars: 30,
            min_chars: 10,
        };
        let chunks = expect_ok(CodeChunker::with_language(config, Some("rust")).chunk(&source));
        assert!(
            chunks.len() > 2,
            "expected the big fn to be split, got {}",
            chunks.len()
        );
        assert!(
            chunks[0].content.contains("fn big()"),
            "first chunk opens the function"
        );
        let last = chunks.last().expect("non-empty");
        assert!(last.content.contains("fn small()"));
        for chunk in &chunks {
            assert!(
                chunk.char_len <= 200,
                "chunk {} exceeded budget: {}",
                chunk.seq,
                chunk.char_len
            );
        }
    }
}
