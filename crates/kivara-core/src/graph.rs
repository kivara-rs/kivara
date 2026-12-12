//! Knowledge Graph Lite: entity extraction and chunk-entity linking.
//!
//! During ingestion, [`extract_entities`] pulls key entities out of chunk
//! content with cheap deterministic heuristics:
//! - **phrases**: runs of capitalized words (dropping leading stopwords) and
//!   mid-line capitalized words or ALL-CAPS acronyms;
//! - **symbols**: code identifiers followed by `(` or preceded by a
//!   declaration keyword (`fn`, `def`, `class`, ...);
//! - **links**: Markdown `[label](url)` labels;
//! - **tags**: `#tag` tokens. Markdown headings such as `# Title` are not tags.
//!
//! Entities are stored once (`entities`) and linked to chunks
//! (`chunk_entities`); chunks sharing an entity boost each other during
//! hybrid search.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

/// Upper bound of entities linked per chunk.
pub const MAX_ENTITIES_PER_CHUNK: usize = 64;

/// Maximum supported traversal depth (schema v8).
pub const MAX_HOPS: u8 = 3;

/// One explained multi-hop path through the entity graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphPath {
    /// Entity keys in traversal order.
    pub entities: Vec<String>,
    /// Chunks that justified each hop (one per hop).
    pub via_chunks: Vec<i64>,
    /// Number of hops taken.
    pub hops: usize,
    /// Human-readable explanation for citations and UIs.
    pub explanation: String,
}

/// Adjacency map: entity key → `(neighbour key, shared chunk id)` edges.
pub type EntityAdjacency = BTreeMap<String, Vec<(String, i64)>>;

/// Breadth-first traversal producing explained paths up to `max_hops`.
///
/// Paths are deterministic: neighbours are visited in insertion order and
/// results are sorted by hop count, then by the joined entity path.
#[must_use]
pub fn multi_hop_paths(
    adjacency: &EntityAdjacency,
    seeds: &[String],
    max_hops: u8,
    limit: usize,
) -> Vec<GraphPath> {
    if limit == 0 || seeds.is_empty() {
        return Vec::new();
    }
    let depth = max_hops.clamp(0, MAX_HOPS);
    let mut out: Vec<GraphPath> = Vec::new();
    let mut seen_paths = std::collections::BTreeSet::new();
    let mut queue: VecDeque<(Vec<String>, Vec<i64>)> = VecDeque::new();
    for seed in seeds {
        queue.push_back((vec![seed.clone()], Vec::new()));
    }
    while let Some((entities, via)) = queue.pop_front() {
        let hops = via.len();
        if hops >= depth as usize {
            continue;
        }
        let tail = match entities.last() {
            Some(tail) => tail,
            None => continue,
        };
        let Some(neighbours) = adjacency.get(tail) else {
            continue;
        };
        for (next, chunk_id) in neighbours {
            if entities.contains(next) {
                continue;
            }
            let mut path = entities.clone();
            path.push(next.clone());
            let mut chunks = via.clone();
            chunks.push(*chunk_id);
            let key = path.join(">");
            if !seen_paths.insert(key) {
                continue;
            }
            out.push(GraphPath {
                entities: path.clone(),
                via_chunks: chunks.clone(),
                hops: chunks.len(),
                explanation: format!(
                    "{} (via chunk {})",
                    path.join(" -> "),
                    chunks.last().copied().unwrap_or(0)
                ),
            });
            if out.len() >= limit {
                break;
            }
            queue.push_back((path, chunks));
        }
        if out.len() >= limit {
            break;
        }
    }
    out.sort_by(|a, b| {
        a.hops
            .cmp(&b.hops)
            .then_with(|| a.entities.join(">").cmp(&b.entities.join(">")))
    });
    out.truncate(limit);
    out
}

/// Minimum length of a code symbol.
const MIN_SYMBOL_LEN: usize = 3;

/// Words that never start an extracted phrase.
const STOPWORDS: &[&str] = &[
    "the", "this", "that", "these", "those", "there", "here", "it", "its", "and", "but", "for",
    "with", "from", "when", "while", "if", "then", "they", "you", "your", "our", "their", "his",
    "her", "she", "he", "we", "a", "an", "in", "on", "at", "by", "as", "to", "of",
];

/// Keywords whose following identifier is treated as a code symbol.
const SYMBOL_KEYWORDS: &[&str] = &[
    "fn",
    "def",
    "class",
    "struct",
    "enum",
    "impl",
    "trait",
    "interface",
    "type",
    "func",
    "function",
    "mod",
    "module",
    "pub",
    "public",
    "private",
    "static",
    "export",
    "const",
    "var",
    "let",
    "async",
    "abstract",
    "package",
    "extern",
];

/// The kind of an extracted entity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityKind {
    /// Capitalized phrase or acronym from prose.
    Phrase,
    /// Code identifier (function, type, ...).
    Symbol,
    /// Markdown link label.
    Link,
    /// `#tag` token.
    Tag,
}

impl EntityKind {
    /// Canonical string stored in the `.kiv` file.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Phrase => "phrase",
            Self::Symbol => "symbol",
            Self::Link => "link",
            Self::Tag => "tag",
        }
    }
}

/// One extracted entity: `key` is the dedup/lookup identity (lowercased,
/// namespaced), `display` is the surface form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityHit {
    /// Deduplicated lookup key (e.g. `kivara corp`, `tag:rustlang`).
    pub key: String,
    /// Surface form as written in the document.
    pub display: String,
    /// Which extractor produced this entity.
    pub kind: EntityKind,
}

/// Extracts entities from chunk content, deduplicated by key and capped at
/// [`MAX_ENTITIES_PER_CHUNK`].
#[must_use]
pub fn extract_entities(content: &str) -> Vec<EntityHit> {
    let mut out: Vec<EntityHit> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    'outer: for source in [
        phrase_entities(content),
        symbol_entities(content),
        link_entities(content),
        tag_entities(content),
    ] {
        for hit in source {
            if seen.insert(hit.key.clone()) {
                out.push(hit);
                if out.len() >= MAX_ENTITIES_PER_CHUNK {
                    break 'outer;
                }
            }
        }
    }
    out
}

fn phrase_entities(content: &str) -> Vec<EntityHit> {
    fn is_capitalized_word(word: &str) -> bool {
        let mut chars = word.chars();
        match chars.next() {
            Some(first) => {
                first.is_uppercase()
                    && word.chars().count() >= 2
                    && word.chars().all(char::is_alphanumeric)
            }
            None => false,
        }
    }

    fn flush_run(run: &mut Vec<&str>, start_index: usize, hits: &mut Vec<EntityHit>) {
        while run
            .first()
            .is_some_and(|word| STOPWORDS.contains(&word.to_lowercase().as_str()))
        {
            run.remove(0);
        }
        match run.len() {
            0 => {}
            1 => {
                let word = run[0];
                let alphabetic: Vec<char> = word.chars().filter(|ch| ch.is_alphabetic()).collect();
                let all_caps =
                    !alphabetic.is_empty() && alphabetic.iter().all(|c| !c.is_lowercase());
                let acronym = word.chars().count() >= 3 && all_caps;
                let notable_cap_word = word.chars().count() >= 4 && start_index > 0;
                if acronym || notable_cap_word {
                    hits.push(EntityHit {
                        key: word.to_lowercase(),
                        display: (*word).to_owned(),
                        kind: EntityKind::Phrase,
                    });
                }
            }
            _ => {
                let display = run.join(" ");
                hits.push(EntityHit {
                    key: display.to_lowercase(),
                    display,
                    kind: EntityKind::Phrase,
                });
            }
        }
        run.clear();
    }

    let mut hits: Vec<EntityHit> = Vec::new();
    for line in content.lines() {
        let words: Vec<&str> = line
            .split(|ch: char| !ch.is_alphanumeric())
            .filter(|word| !word.is_empty())
            .collect();
        let mut run: Vec<&str> = Vec::new();
        let mut run_start = 0usize;
        for (index, word) in words.iter().enumerate() {
            if is_capitalized_word(word) {
                if run.is_empty() {
                    run_start = index;
                }
                run.push(word);
            } else {
                flush_run(&mut run, run_start, &mut hits);
            }
        }
        flush_run(&mut run, run_start, &mut hits);
    }
    hits
}

fn symbol_entities(content: &str) -> Vec<EntityHit> {
    let mut hits: Vec<EntityHit> = Vec::new();
    for line in content.lines() {
        // Collect (start, end, word) runs of identifier characters.
        let mut tokens: Vec<(usize, usize, &str)> = Vec::new();
        let bytes = line.as_bytes();
        let mut index = 0usize;
        while index < bytes.len() {
            let is_ident_byte = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
            if is_ident_byte(bytes[index]) {
                let start = index;
                while index < bytes.len() && is_ident_byte(bytes[index]) {
                    index += 1;
                }
                tokens.push((start, index, &line[start..index]));
            } else {
                index += 1;
            }
        }
        for (position, (_, end, word)) in tokens.iter().enumerate() {
            if word.chars().count() < MIN_SYMBOL_LEN {
                continue;
            }
            let first = word.chars().next().unwrap_or('0');
            if !(first.is_ascii_alphabetic() || first == '_') {
                continue;
            }
            let previous = if position == 0 {
                None
            } else {
                Some(tokens[position - 1].2)
            };
            let next = line[(*end)..].chars().find(|ch| !ch.is_whitespace());
            let called = next == Some('(');
            let declared = previous.is_some_and(|token| SYMBOL_KEYWORDS.contains(&token));
            if called || declared {
                hits.push(EntityHit {
                    key: (*word).to_lowercase(),
                    display: (*word).to_owned(),
                    kind: EntityKind::Symbol,
                });
            }
        }
    }
    hits
}

fn link_entities(content: &str) -> Vec<EntityHit> {
    let chars: Vec<char> = content.chars().collect();
    let mut hits: Vec<EntityHit> = Vec::new();
    let mut index = 0usize;
    while index < chars.len() {
        if chars[index] != '[' {
            index += 1;
            continue;
        }
        let mut close = index + 1;
        while close < chars.len() && chars[close] != ']' {
            close += 1;
        }
        if close >= chars.len() || close + 1 >= chars.len() || chars[close + 1] != '(' {
            index += 1;
            continue;
        }
        let label: String = chars[index + 1..close].iter().collect();
        let mut paren_end = close + 2;
        while paren_end < chars.len() && chars[paren_end] != ')' {
            paren_end += 1;
        }
        if paren_end >= chars.len() {
            index += 1;
            continue;
        }
        let trimmed = label.trim();
        if !trimmed.is_empty() && trimmed.chars().count() <= 80 {
            hits.push(EntityHit {
                key: format!("link:{}", trimmed.to_lowercase()),
                display: trimmed.to_owned(),
                kind: EntityKind::Link,
            });
        }
        index = paren_end + 1;
    }
    hits
}

fn tag_entities(content: &str) -> Vec<EntityHit> {
    let mut hits: Vec<EntityHit> = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim_start();
        let bytes = trimmed.as_bytes();
        let mut index = 0usize;
        while index < bytes.len() {
            if bytes[index] != b'#' {
                index += 1;
                continue;
            }
            let hash_run_start = index;
            while index < bytes.len() && bytes[index] == b'#' {
                index += 1;
            }
            // `# Title` (whitespace after the run) is a heading, not a tag.
            if index >= bytes.len() || !(bytes[index].is_ascii_alphanumeric()) {
                continue;
            }
            let word_start = index;
            while index < bytes.len()
                && (bytes[index].is_ascii_alphanumeric() || bytes[index] == b'_')
            {
                index += 1;
            }
            let word = &trimmed[word_start..index];
            if word.chars().count() >= 2 {
                hits.push(EntityHit {
                    key: format!("tag:{}", word.to_lowercase()),
                    display: trimmed[hash_run_start..index].to_owned(),
                    kind: EntityKind::Tag,
                });
            }
        }
    }
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(hits: &[EntityHit]) -> Vec<String> {
        hits.iter().map(|hit| hit.key.clone()).collect()
    }

    #[test]
    fn capitalized_phrases_are_extracted() {
        let hits = extract_entities("Kivara Corp builds fast retrieval engines.");
        assert!(keys(&hits).contains(&String::from("kivara corp")));
    }

    #[test]
    fn leading_stopwords_are_dropped() {
        let hits = extract_entities("The Quick Brown Fox jumps.");
        assert!(keys(&hits).contains(&String::from("quick brown fox")));
        assert!(!keys(&hits).contains(&String::from("the quick brown fox")));
    }

    #[test]
    fn acronyms_are_extracted_but_line_initial_words_are_not() {
        let hits = extract_entities("HNSW powers the graph.\nRetrieval quality matters.");
        assert!(keys(&hits).contains(&String::from("hnsw")));
        assert!(
            !keys(&hits).contains(&String::from("retrieval")),
            "line-initial single capitalized words are skipped"
        );
    }

    #[test]
    fn code_symbols_are_extracted() {
        let hits = extract_entities(
            "fn ingest_data(payload: &Payload) -> Result<Chunk> {\n    let chunk = build_chunk(payload);\n}",
        );
        let keys = keys(&hits);
        assert!(
            keys.contains(&String::from("ingest_data")),
            "called function"
        );
        assert!(
            keys.contains(&String::from("build_chunk")),
            "called function"
        );
        assert!(
            !keys.contains(&String::from("payload")),
            "plain parameters are not symbols"
        );
    }

    #[test]
    fn declared_symbols_are_extracted() {
        let hits = extract_entities("class ingestion_service:\n    def load(self):");
        let extracted = keys(&hits);
        assert!(extracted.contains(&String::from("ingestion_service")));
        assert!(extracted.contains(&String::from("load")));
    }

    #[test]
    fn markdown_links_become_entities() {
        let hits =
            extract_entities("See the [OpenCode Manual](https://example.com/manual) for details.");
        assert!(keys(&hits).contains(&String::from("link:opencode manual")));
    }

    #[test]
    fn tags_are_extracted_but_not_headings() {
        let hits = extract_entities("# Heading One\nBody mentions #rustlang and #kivara tips");
        let extracted = keys(&hits);
        assert!(extracted.contains(&String::from("tag:rustlang")));
        assert!(extracted.contains(&String::from("tag:kivara")));
        assert!(!extracted.contains(&String::from("tag:heading")));
    }

    #[test]
    fn entities_are_deduplicated_by_key_and_capped() {
        let many_links: String = (0..100)
            .map(|index| format!("[Link {index}](https://example.com/{index}) "))
            .collect();
        let hits = extract_entities(&many_links);
        assert_eq!(hits.len(), MAX_ENTITIES_PER_CHUNK);
        let duplicated = extract_entities("Rust is great. Rust is fast. rust() is a symbol call.");
        let rust_hits = duplicated.iter().filter(|hit| hit.key == "rust").count();
        assert_eq!(
            rust_hits, 1,
            "phrase and symbol forms of the same key merge"
        );
    }

    #[test]
    fn empty_and_unmarked_text_yield_no_entities() {
        assert!(extract_entities("").is_empty());
        assert!(extract_entities("plain lower case text without markers").is_empty());
    }

    #[test]
    fn entity_kinds_serialize() {
        assert_eq!(EntityKind::Phrase.as_str(), "phrase");
        assert_eq!(EntityKind::Symbol.as_str(), "symbol");
        assert_eq!(EntityKind::Link.as_str(), "link");
        assert_eq!(EntityKind::Tag.as_str(), "tag");
    }

    #[test]
    fn multi_hop_traversal_is_bounded_and_explained() {
        let mut adjacency = EntityAdjacency::new();
        adjacency.insert(
            "alpha".into(),
            vec![("beta".into(), 1), ("gamma".into(), 2)],
        );
        adjacency.insert("beta".into(), vec![("delta".into(), 3)]);
        adjacency.insert("gamma".into(), vec![("epsilon".into(), 4)]);
        let paths = multi_hop_paths(&adjacency, &["alpha".into()], 2, 8);
        assert!(paths.iter().any(|path| path.entities
            == vec!["alpha".to_string(), "beta".to_string(), "delta".to_string()]));
        assert!(paths.iter().all(|path| path.hops <= 2));
        assert!(
            paths
                .iter()
                .all(|path| path.explanation.contains("via chunk"))
        );
        let one = multi_hop_paths(&adjacency, &["alpha".into()], 1, 8);
        assert_eq!(one.len(), 2);
        assert!(multi_hop_paths(&adjacency, &[], 3, 8).is_empty());
        assert!(
            multi_hop_paths(&adjacency, &["alpha".into()], 99, 8)
                .iter()
                .all(|path| path.hops <= MAX_HOPS as usize)
        );
    }
}
