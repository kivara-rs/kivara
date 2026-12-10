//! Amharic & low-resource language retrieval sandbox.
//!
//! FTS5's `unicode61` tokenizer keeps Ethiopic syllables as token characters,
//! but low-resource queries still fail for two reasons: punctuation such as
//! `።` `፣` `፤` is not normalized, and there is no language-aware stopword /
//! synonym / lane-weight policy. This module supplies:
//!
//! * Unicode **script & language detection** (`Ethiopic`/Amharic, `Arabic`,
//!   `CJK`, `Cyrillic`, `Latin`);
//! * **Ethiopic-aware normalization** and script-preserving tokenization;
//! * a [`LanguageRouter`] that auto-selects an embedding/recipe per detected
//!   language and media type;
//! * portable **Language Tuning Packages** (`.kiv-tune.json`) with a built-in
//!   Amharic starter pack, independent of any external telemetry;
//! * a sandbox workflow to inspect low-scoring matches, annotate expected
//!   results and tune BM25/vector/graph weights from those annotations.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::media::MediaType;

/// Maximum accepted size of a tuning package (bomb guard).
pub const MAX_TUNE_BYTES: usize = 1024 * 1024;

/// Format tag stored in every tuning package.
pub const TUNE_FORMAT: &str = "kivara-tune/1";

/// Errors raised by the language sandbox.
#[derive(Debug, Error)]
pub enum LangSandboxError {
    /// A tuning package failed schema or value validation.
    #[error("invalid tuning package: {0}")]
    InvalidPackage(String),
    /// A language code was not recognized.
    #[error("unsupported language code: {0}")]
    UnsupportedLanguage(String),
    /// A package exceeded [`MAX_TUNE_BYTES`].
    #[error("tuning package too large: {0} bytes")]
    PackageTooLarge(usize),
    /// The package could not be read or written.
    #[error("tuning package io error: {0}")]
    Io(String),
}

/// Unicode script families the sandbox distinguishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Script {
    /// Ge'ez / Ethiopic (Amharic, Tigrinya, ...).
    Ethiopic,
    /// Arabic script.
    Arabic,
    /// Han / Hiragana / Katakana / Hangul.
    Cjk,
    /// Cyrillic script.
    Cyrillic,
    /// Latin script.
    Latin,
    /// No recognizable script (digits, symbols, mixed noise).
    Other,
}

impl Script {
    /// Canonical lowercase name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ethiopic => "ethiopic",
            Self::Arabic => "arabic",
            Self::Cjk => "cjk",
            Self::Cyrillic => "cyrillic",
            Self::Latin => "latin",
            Self::Other => "other",
        }
    }

    /// Parses a canonical script name.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ethiopic" | "geez" | "ge'ez" => Some(Self::Ethiopic),
            "arabic" => Some(Self::Arabic),
            "cjk" | "han" => Some(Self::Cjk),
            "cyrillic" => Some(Self::Cyrillic),
            "latin" => Some(Self::Latin),
            "other" => Some(Self::Other),
            _ => None,
        }
    }

    /// Default BCP-47-ish language code for this script.
    #[must_use]
    pub fn default_language(self) -> &'static str {
        match self {
            Self::Ethiopic => "am",
            Self::Arabic => "ar",
            Self::Cjk => "zh",
            Self::Cyrillic => "ru",
            Self::Latin => "en",
            Self::Other => "und",
        }
    }
}

/// Result of script and language detection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectedLanguage {
    /// Default language code for the dominant script.
    pub code: String,
    /// Dominant script.
    pub script: Script,
    /// Fraction of script-bearing characters belonging to the dominant script.
    pub confidence: f32,
    /// Number of script-bearing characters seen.
    pub letters: usize,
}

fn script_of(ch: char) -> Option<Script> {
    let code = u32::from(ch);
    // Ethiopic (Ge'ez) block including extensions and punctuation is handled
    // separately for punctuation; only letters/syllables count here.
    if (0x1200..=0x137f).contains(&code) {
        return Some(Script::Ethiopic);
    }
    if (0x0600..=0x06ff).contains(&code)
        || (0x0750..=0x077f).contains(&code)
        || (0x08a0..=0x08ff).contains(&code)
    {
        return Some(Script::Arabic);
    }
    if (0x3040..=0x30ff).contains(&code)
        || (0x3400..=0x4dbf).contains(&code)
        || (0x4e00..=0x9fff).contains(&code)
        || (0xac00..=0xd7af).contains(&code)
    {
        return Some(Script::Cjk);
    }
    if (0x0400..=0x052f).contains(&code) {
        return Some(Script::Cyrillic);
    }
    if ch.is_ascii_alphabetic() || (0x00c0..=0x024f).contains(&code) {
        return Some(Script::Latin);
    }
    None
}

/// Detects the dominant script and its default language code.
#[must_use]
pub fn detect_language(text: &str) -> DetectedLanguage {
    let mut counts: BTreeMap<Script, usize> = BTreeMap::new();
    let mut letters = 0usize;
    for ch in text.chars() {
        if let Some(script) = script_of(ch) {
            *counts.entry(script).or_insert(0) += 1;
            letters += 1;
        }
    }
    let dominant = counts
        .iter()
        .max_by_key(|(script, count)| (**count, script_rank(**script)))
        .map(|(script, _)| *script)
        .unwrap_or(Script::Other);
    let dominant_count = counts.get(&dominant).copied().unwrap_or(0);
    DetectedLanguage {
        code: dominant.default_language().to_string(),
        script: dominant,
        confidence: if letters == 0 {
            0.0
        } else {
            dominant_count as f32 / letters as f32
        },
        letters,
    }
}

fn script_rank(script: Script) -> u8 {
    match script {
        Script::Ethiopic => 5,
        Script::Arabic => 4,
        Script::Cjk => 3,
        Script::Cyrillic => 2,
        Script::Latin => 1,
        Script::Other => 0,
    }
}

/// Detects the dominant script (convenience wrapper).
#[must_use]
pub fn detect_script(text: &str) -> Script {
    detect_language(text).script
}

/// True for Ge'ez/Ethiopic punctuation that must become a word boundary.
fn is_ethiopic_punctuation(ch: char) -> bool {
    (0x1360..=0x1368).contains(&(u32::from(ch)))
}

/// True for Ethiopic letters, syllables and digits (script-preserving).
fn is_ethiopic_token_char(ch: char) -> bool {
    let code = u32::from(ch);
    (0x1200..=0x135a).contains(&code)
        || (0x1369..=0x137c).contains(&code)
        || ch.is_ascii_alphanumeric()
}

/// Normalizes text for Ethiopic retrieval.
///
/// Ge'ez punctuation (`።` full stop, `፣` comma, `፤` semicolon, `፥` colon,
/// `፦` preface colon, `፧` question mark, `፨` paragraph separator and the
/// `፡` word separator) becomes whitespace, ASCII upper case is folded, and
/// all other characters are preserved so no script information is lost.
#[must_use]
pub fn normalize_ethiopic(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if is_ethiopic_punctuation(ch) {
            out.push(' ');
        } else if ch.is_ascii_uppercase() {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

/// Script-preserving tokenization.
///
/// * Ethiopic keeps whole syllable runs (modern Amharic words) intact;
/// * CJK emits both unigrams and bigrams (FTS5 `unicode61` splits Han into
///   single characters, so bigrams recover phrase precision);
/// * other scripts use lowercased alphanumeric runs.
#[must_use]
pub fn tokenize(text: &str, script: Script, stopwords: &[String]) -> Vec<String> {
    let normalized = match script {
        Script::Ethiopic => normalize_ethiopic(text),
        _ => text.to_lowercase(),
    };
    let mut tokens = Vec::new();
    match script {
        Script::Ethiopic => {
            let mut current = String::new();
            for ch in normalized.chars() {
                if is_ethiopic_token_char(ch) {
                    current.push(ch);
                } else if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
            }
            if !current.is_empty() {
                tokens.push(current);
            }
        }
        Script::Cjk => {
            let chars: Vec<char> = normalized
                .chars()
                .filter(|ch| ch.is_alphanumeric())
                .collect();
            for ch in &chars {
                tokens.push(ch.to_string());
            }
            for pair in chars.windows(2) {
                tokens.push(format!("{}{}", pair[0], pair[1]));
            }
        }
        _ => {
            let mut current = String::new();
            for ch in normalized.chars() {
                if ch.is_alphanumeric() {
                    current.push(ch);
                } else if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
            }
            if !current.is_empty() {
                tokens.push(current);
            }
        }
    }
    tokens
        .into_iter()
        .filter(|token| !token.is_empty())
        .filter(|token| token.chars().count() >= min_token_len(script))
        .filter(|token| {
            !stopwords
                .iter()
                .any(|word| word.eq_ignore_ascii_case(token))
        })
        .collect()
}

fn min_token_len(script: Script) -> usize {
    match script {
        Script::Cjk | Script::Ethiopic => 1,
        _ => 2,
    }
}

/// A portable, language-specific retrieval policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TuningPackage {
    /// Format tag ([`TUNE_FORMAT`]).
    pub format: String,
    /// Language code (`am`, `ar`, `zh`, ...).
    pub language: String,
    /// Dominant script.
    pub script: Script,
    /// Human-readable name.
    pub display_name: String,
    /// Weight of the lexical BM25 lane.
    pub bm25_weight: f64,
    /// Weight of the dense vector lane.
    pub vector_weight: f64,
    /// Weight of the knowledge-graph lane.
    pub graph_weight: f64,
    /// Terms removed from queries before FTS5 matching.
    pub stopwords: Vec<String>,
    /// Query expansion map (canonical term → alternatives).
    pub synonyms: BTreeMap<String, Vec<String>>,
    /// Tokenizer recipe identifier.
    pub tokenizer: String,
    /// Free-form notes.
    pub notes: String,
    /// Whether this package ships with the engine.
    pub builtin: bool,
}

impl Default for TuningPackage {
    fn default() -> Self {
        Self {
            format: TUNE_FORMAT.to_string(),
            language: "en".to_string(),
            script: Script::Latin,
            display_name: "Default Latin".to_string(),
            bm25_weight: 1.0,
            vector_weight: 1.0,
            graph_weight: 0.5,
            stopwords: vec![
                "the".into(),
                "a".into(),
                "an".into(),
                "of".into(),
                "and".into(),
                "or".into(),
                "to".into(),
                "in".into(),
                "is".into(),
                "for".into(),
            ],
            synonyms: BTreeMap::new(),
            tokenizer: "unicode61".to_string(),
            notes: String::new(),
            builtin: false,
        }
    }
}

impl TuningPackage {
    /// Validates format, language, weights and synonym sanity.
    ///
    /// # Errors
    /// Fails on an unknown format tag, unknown language or invalid weights.
    pub fn validate(&self) -> Result<(), LangSandboxError> {
        if self.format != TUNE_FORMAT {
            return Err(LangSandboxError::InvalidPackage(format!(
                "expected format {TUNE_FORMAT}, got {}",
                self.format
            )));
        }
        if self.language.trim().is_empty() || self.language.len() > 16 {
            return Err(LangSandboxError::InvalidPackage(
                "language code must be 1..=16 non-empty characters".into(),
            ));
        }
        let weights = [
            ("bm25_weight", self.bm25_weight),
            ("vector_weight", self.vector_weight),
            ("graph_weight", self.graph_weight),
        ];
        for (name, weight) in weights {
            if !weight.is_finite() || !(0.0..=16.0).contains(&weight) {
                return Err(LangSandboxError::InvalidPackage(format!(
                    "{name} must be finite and within 0..=16"
                )));
            }
        }
        if self.bm25_weight + self.vector_weight + self.graph_weight <= 0.0 {
            return Err(LangSandboxError::InvalidPackage(
                "at least one lane weight must be positive".into(),
            ));
        }
        if self.stopwords.len() > 10_000 || self.synonyms.len() > 10_000 {
            return Err(LangSandboxError::InvalidPackage(
                "stopword/synonym tables are too large".into(),
            ));
        }
        for (key, values) in &self.synonyms {
            if key.trim().is_empty() || values.iter().any(|value| value.trim().is_empty()) {
                return Err(LangSandboxError::InvalidPackage(
                    "synonym keys and values must be non-empty".into(),
                ));
            }
        }
        Ok(())
    }

    /// Serializes to pretty JSON.
    ///
    /// # Errors
    /// Fails on serialization errors.
    pub fn to_json(&self) -> Result<String, LangSandboxError> {
        serde_json::to_string_pretty(self)
            .map_err(|error| LangSandboxError::InvalidPackage(error.to_string()))
    }

    /// Parses a JSON tuning package with a hard size bound.
    ///
    /// # Errors
    /// Fails on oversize, malformed JSON or validation errors.
    pub fn from_json(text: &str) -> Result<Self, LangSandboxError> {
        if text.len() > MAX_TUNE_BYTES {
            return Err(LangSandboxError::PackageTooLarge(text.len()));
        }
        let package: Self = serde_json::from_str(text)
            .map_err(|error| LangSandboxError::InvalidPackage(error.to_string()))?;
        package.validate()?;
        Ok(package)
    }
}

/// The built-in starter tuning pack for Amharic (Ethiopic).
///
/// Includes common Amharic stopwords, a small synonym table and a lexical-heavy
/// weight profile (dense vectors are typically weakest for low-resource
/// languages, while script-preserving BM25 is strongest).
#[must_use]
pub fn amharic_starter_pack() -> TuningPackage {
    let mut synonyms = BTreeMap::new();
    synonyms.insert(
        "ሰላም".to_string(),
        vec!["ሰላም".to_string(), "peace".to_string(), "hello".to_string()],
    );
    synonyms.insert(
        "መጽሐፍ".to_string(),
        vec!["መጽሐፍ".to_string(), "book".to_string(), "መፅሐፍ".to_string()],
    );
    synonyms.insert(
        "ፍለጋ".to_string(),
        vec![
            "ፍለጋ".to_string(),
            "search".to_string(),
            "retrieval".to_string(),
        ],
    );
    synonyms.insert(
        "ማሽን".to_string(),
        vec!["ማሽን".to_string(), "machine".to_string()],
    );
    TuningPackage {
        format: TUNE_FORMAT.to_string(),
        language: "am".to_string(),
        script: Script::Ethiopic,
        display_name: "Amharic (Ethiopic) starter".to_string(),
        bm25_weight: 1.5,
        vector_weight: 0.75,
        graph_weight: 0.5,
        stopwords: vec![
            "እና".into(),
            "ወይም".into(),
            "ነው".into(),
            "ናቸው".into(),
            "በ".into(),
            "ውስጥ".into(),
            "ከ".into(),
            "ላይ".into(),
            "የ".into(),
            "አንድ".into(),
        ],
        synonyms,
        tokenizer: "ethiopic-preserving".to_string(),
        notes: "Built-in starter: Ethiopic punctuation normalization, syllable-preserving \
                tokens, lexical-heavy weights and a small Amharic↔English synonym table."
            .to_string(),
        builtin: true,
    }
}

/// Returns the built-in pack for a language, if one ships with the engine.
#[must_use]
pub fn builtin_pack(language: &str) -> Option<TuningPackage> {
    match language.trim().to_ascii_lowercase().as_str() {
        "am" | "amharic" | "ethiopic" => Some(amharic_starter_pack()),
        _ => None,
    }
}

/// Writes a tuning package to a `.kiv-tune.json` file.
///
/// # Errors
/// Fails on serialization, validation or I/O errors.
pub fn export_tuning_pack(path: &Path, package: &TuningPackage) -> Result<(), LangSandboxError> {
    package.validate()?;
    let json = package.to_json()?;
    if json.len() > MAX_TUNE_BYTES {
        return Err(LangSandboxError::PackageTooLarge(json.len()));
    }
    std::fs::write(path, json).map_err(|error| LangSandboxError::Io(error.to_string()))
}

/// Reads a tuning package from a `.kiv-tune.json` file with a size bound.
///
/// # Errors
/// Fails on oversize, I/O, JSON or validation errors.
pub fn import_tuning_pack(path: &Path) -> Result<TuningPackage, LangSandboxError> {
    let metadata =
        std::fs::metadata(path).map_err(|error| LangSandboxError::Io(error.to_string()))?;
    if metadata.len() as usize > MAX_TUNE_BYTES {
        return Err(LangSandboxError::PackageTooLarge(metadata.len() as usize));
    }
    let text =
        std::fs::read_to_string(path).map_err(|error| LangSandboxError::Io(error.to_string()))?;
    TuningPackage::from_json(&text)
}

/// Builds a safe FTS5 MATCH expression using a language tuning package.
///
/// Terms are quoted, OR-joined, stopword-filtered and synonym-expanded, so
/// user input never reaches FTS5 syntax and Amharic punctuation never becomes
/// a spurious token.
#[must_use]
pub fn build_fts_query(query: &str, package: Option<&TuningPackage>) -> String {
    let detected = detect_language(query);
    let default_pack = builtin_pack(&detected.code).unwrap_or_default();
    let pack = package.unwrap_or(&default_pack);
    let mut terms = tokenize(query, detected.script, &pack.stopwords);
    if let Some(package) = package {
        let mut expanded = Vec::new();
        for term in &terms {
            if let Some(alternatives) = package.synonyms.get(&term.to_lowercase()) {
                for alternative in alternatives {
                    let candidate = alternative.to_lowercase();
                    if !expanded.contains(&candidate) {
                        expanded.push(candidate);
                    }
                }
            }
        }
        terms.extend(expanded);
    }
    let mut out = String::new();
    let mut seen = std::collections::BTreeSet::new();
    for term in terms {
        let term = term.replace('"', "");
        if term.is_empty() || !seen.insert(term.clone()) {
            continue;
        }
        if !out.is_empty() {
            out.push_str(" OR ");
        }
        out.push('"');
        out.push_str(&term);
        out.push('"');
    }
    out
}

/// Blends three lane scores with a tuning package's weights.
#[must_use]
pub fn blend_score(bm25: f64, vector: f64, graph: f64, package: &TuningPackage) -> f64 {
    let total = package.bm25_weight + package.vector_weight + package.graph_weight;
    if total <= 0.0 {
        return 0.0;
    }
    (bm25 * package.bm25_weight + vector * package.vector_weight + graph * package.graph_weight)
        / total
}

/// Auto-selected embedding/recipe for a detected language and media type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRecipe {
    /// Model identifier to use.
    pub model_id: String,
    /// Retrieval recipe (`text-shared`, `transcript`, `lexical-first`, ...).
    pub recipe: String,
    /// Human-readable reason for the selection.
    pub reason: String,
    /// Expected embedding dimension.
    pub dimension: usize,
}

/// Routes a detected language + optional media type to a model recipe.
#[derive(Debug, Clone, Copy, Default)]
pub struct LanguageRouter;

impl LanguageRouter {
    /// Selects the optimal recipe.
    #[must_use]
    pub fn select(language: &DetectedLanguage, media_type: Option<MediaType>) -> ModelRecipe {
        match media_type {
            Some(MediaType::Image) => ModelRecipe {
                model_id: "kivara-multimodal-shared-v1".to_string(),
                recipe: "text-image-shared-space".to_string(),
                reason: "caption tokens plus a content fingerprint in the deterministic \
                         shared space; no local vision model (neural CLIP/SigLIP planned \
                         for v0.2.0)"
                    .to_string(),
                dimension: 256,
            },
            Some(MediaType::Audio) => ModelRecipe {
                model_id: "kivara-multimodal-shared-v1".to_string(),
                recipe: "audio-transcript-then-text".to_string(),
                reason: "user-supplied transcript/caption plus a content fingerprint; no \
                         local speech recognition (neural Whisper-style encoder planned \
                         for v0.2.0)"
                    .to_string(),
                dimension: 256,
            },
            Some(MediaType::Video) => ModelRecipe {
                model_id: "kivara-multimodal-shared-v1".to_string(),
                recipe: "video-segment-transcript".to_string(),
                reason: "header-probed segments plus caption in the shared space; no frame \
                         decoding or embedded transcription (planned for v0.2.0)"
                    .to_string(),
                dimension: 256,
            },
            None => match language.script {
                Script::Ethiopic => ModelRecipe {
                    model_id: "multilingual-e5-small".to_string(),
                    recipe: "amharic-lexical-first".to_string(),
                    reason: "low-resource Ethiopic: multilingual model + Amharic tuning pack, \
                             lexical lane weighted above dense vectors"
                        .to_string(),
                    dimension: 384,
                },
                Script::Arabic => ModelRecipe {
                    model_id: "multilingual-e5-small".to_string(),
                    recipe: "arabic-multilingual".to_string(),
                    reason: "Arabic script needs a multilingual embedding model".to_string(),
                    dimension: 384,
                },
                Script::Cjk => ModelRecipe {
                    model_id: "bge-m3".to_string(),
                    recipe: "cjk-bigram".to_string(),
                    reason: "CJK benefits from bigram-aware tokenization and a multilingual model"
                        .to_string(),
                    dimension: 1024,
                },
                Script::Cyrillic => ModelRecipe {
                    model_id: "multilingual-e5-small".to_string(),
                    recipe: "cyrillic-multilingual".to_string(),
                    reason: "Cyrillic script needs a multilingual embedding model".to_string(),
                    dimension: 384,
                },
                Script::Latin | Script::Other => ModelRecipe {
                    model_id: "kivara-hashing-v1".to_string(),
                    recipe: "hybrid-default".to_string(),
                    reason: "Latin text uses the default offline shared-space embedder".to_string(),
                    dimension: 256,
                },
            },
        }
    }

    /// Convenience wrapper that detects the language from raw text.
    #[must_use]
    pub fn select_for_text(text: &str, media_type: Option<MediaType>) -> ModelRecipe {
        Self::select(&detect_language(text), media_type)
    }
}

/// One inspected low-scoring / bad match in the sandbox.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SandboxCase {
    /// The query that was inspected.
    pub query: String,
    /// The expected document/chunk id.
    pub expected_id: String,
    /// Rank of the expected id (`None` when absent).
    pub rank: Option<usize>,
    /// Score of the expected id (`0.0` when absent).
    pub observed_score: f32,
    /// `good`, `low` or `miss`.
    pub verdict: String,
    /// Script detected for the query.
    pub script: Script,
}

/// Summary of a sandbox inspection session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SandboxReport {
    /// Language code of the inspected queries.
    pub language: String,
    /// Script of the inspected queries.
    pub script: Script,
    /// Number of inspected cases.
    pub cases: usize,
    /// Cases whose expected id was missing or below `threshold`.
    pub low_scoring: usize,
    /// Hit@K over inspected cases.
    pub hit_at_k: f64,
    /// Threshold used to classify a low score.
    pub threshold: f32,
    /// Cases in inspection order.
    pub details: Vec<SandboxCase>,
}

/// Inspects one query's ranked results against an expected id.
#[must_use]
pub fn inspect_match(
    query: &str,
    expected_id: &str,
    ranked: &[(String, f32)],
    threshold: f32,
    k: usize,
) -> SandboxCase {
    let detected = detect_language(query);
    let position = ranked.iter().take(k).position(|(id, _)| id == expected_id);
    match position {
        Some(index) => {
            let score = ranked[index].1;
            SandboxCase {
                query: query.to_string(),
                expected_id: expected_id.to_string(),
                rank: Some(index + 1),
                observed_score: score,
                verdict: if score < threshold { "low" } else { "good" }.to_string(),
                script: detected.script,
            }
        }
        None => SandboxCase {
            query: query.to_string(),
            expected_id: expected_id.to_string(),
            rank: None,
            observed_score: 0.0,
            verdict: "miss".to_string(),
            script: detected.script,
        },
    }
}

/// Aggregates inspected cases into a report.
#[must_use]
pub fn summarize_cases(cases: &[SandboxCase], k: usize, threshold: f32) -> SandboxReport {
    let hits = cases
        .iter()
        .filter(|case| case.rank.is_some_and(|rank| rank <= k))
        .count();
    let low_scoring = cases.iter().filter(|case| case.verdict != "good").count();
    let script = cases.first().map_or(Script::Other, |case| case.script);
    SandboxReport {
        language: script.default_language().to_string(),
        script,
        cases: cases.len(),
        low_scoring,
        hit_at_k: if cases.is_empty() {
            0.0
        } else {
            hits as f64 / cases.len() as f64
        },
        threshold,
        details: cases.to_vec(),
    }
}

/// One annotated training sample for weight tuning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TuningSample {
    /// Expected document/chunk id.
    pub expected_id: String,
    /// Candidates with their three lane scores (lexical, vector, graph).
    pub candidates: Vec<(String, f64, f64, f64)>,
}

/// Result of a weight-tuning grid search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TuningOutcome {
    /// Best package found.
    pub package: TuningPackage,
    /// Mean reciprocal rank achieved with the best weights.
    pub score: f64,
    /// Number of weight combinations evaluated.
    pub evaluated: usize,
}

/// Grid-searches BM25/vector/graph weights against annotated samples.
///
/// Fully deterministic, local and telemetry-free: it only needs the lane
/// scores already computed by the sandbox.
#[must_use]
pub fn tune_weights(samples: &[TuningSample], base: &TuningPackage) -> TuningOutcome {
    const GRID: [f64; 5] = [0.0, 0.5, 1.0, 1.5, 2.0];
    let mut best = TuningOutcome {
        package: base.clone(),
        score: evaluate_weights(samples, base),
        evaluated: 0,
    };
    let mut evaluated = 0usize;
    for bm25_weight in GRID {
        for vector_weight in GRID {
            for graph_weight in GRID {
                evaluated += 1;
                if bm25_weight + vector_weight + graph_weight <= 0.0 {
                    continue;
                }
                let candidate = TuningPackage {
                    bm25_weight,
                    vector_weight,
                    graph_weight,
                    ..base.clone()
                };
                let score = evaluate_weights(samples, &candidate);
                if score > best.score {
                    best = TuningOutcome {
                        package: candidate,
                        score,
                        evaluated,
                    };
                }
            }
        }
    }
    best.evaluated = evaluated;
    best
}

fn evaluate_weights(samples: &[TuningSample], package: &TuningPackage) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut reciprocal = 0.0f64;
    for sample in samples {
        let mut scored: Vec<(&str, f64)> = sample
            .candidates
            .iter()
            .map(|(id, bm25, vector, graph)| {
                (id.as_str(), blend_score(*bm25, *vector, *graph, package))
            })
            .collect();
        scored.sort_by(|left, right| right.1.total_cmp(&left.1).then_with(|| left.0.cmp(right.0)));
        if let Some(rank) = scored
            .iter()
            .position(|(id, _)| *id == sample.expected_id.as_str())
        {
            reciprocal += 1.0 / f64::from(rank as u32 + 1);
        }
    }
    reciprocal / samples.len() as f64
}

/// Per-language and per-script counts over a text corpus.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageStats {
    /// Total text chunks inspected.
    pub chunks: usize,
    /// Chunk count per detected language code.
    pub per_language: BTreeMap<String, usize>,
    /// Chunk count per detected script.
    pub per_script: BTreeMap<String, usize>,
    /// Chunks detected as low-resource (Ethiopic/Arabic/Cyrillic).
    pub low_resource: usize,
}

/// Computes language/script statistics over a bounded slice of chunk text.
#[must_use]
pub fn language_stats(texts: &[&str]) -> LanguageStats {
    let mut per_language = BTreeMap::new();
    let mut per_script = BTreeMap::new();
    let mut low_resource = 0usize;
    for text in texts {
        let detected = detect_language(text);
        *per_language.entry(detected.code.clone()).or_insert(0) += 1;
        *per_script
            .entry(detected.script.as_str().to_string())
            .or_insert(0) += 1;
        if matches!(
            detected.script,
            Script::Ethiopic | Script::Arabic | Script::Cyrillic
        ) {
            low_resource += 1;
        }
    }
    LanguageStats {
        chunks: texts.len(),
        per_language,
        per_script,
        low_resource,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_scripts_and_languages() {
        assert_eq!(detect_script("ሰላም ዓለም"), Script::Ethiopic);
        assert_eq!(detect_language("ሰላም ዓለም").code, "am");
        assert_eq!(detect_script("مرحبا بالعالم"), Script::Arabic);
        assert_eq!(detect_script("東京の検索"), Script::Cjk);
        assert_eq!(detect_script("Привет мир"), Script::Cyrillic);
        assert_eq!(detect_script("hybrid retrieval"), Script::Latin);
    }

    #[test]
    fn ethiopic_punctuation_becomes_word_boundaries() {
        let normalized = normalize_ethiopic("ሰላም።ዓለም፣እና፤መጽሐፍ፧");
        assert!(!normalized.contains('።'));
        assert!(!normalized.contains('፣'));
        assert_eq!(normalized.matches(' ').count(), 4);
        let tokens = tokenize("ሰላም።ዓለም፣መጽሐፍ፧", Script::Ethiopic, &[]);
        assert_eq!(tokens, vec!["ሰላም", "ዓለም", "መጽሐፍ"]);
    }

    #[test]
    fn cjk_emits_unigrams_and_bigrams() {
        let tokens = tokenize("東京", Script::Cjk, &[]);
        assert!(tokens.contains(&"東".to_string()));
        assert!(tokens.contains(&"京".to_string()));
        assert!(tokens.contains(&"東京".to_string()));
    }

    #[test]
    fn amharic_pack_roundtrips_through_json() {
        let pack = amharic_starter_pack();
        let json = pack.to_json().expect("serialize");
        let restored = TuningPackage::from_json(&json).expect("parse");
        assert_eq!(pack, restored);
        assert!(json.contains("kivara-tune/1"));
        assert!(json.contains("Amharic"));
    }

    #[test]
    fn invalid_packages_are_rejected() {
        let mut pack = amharic_starter_pack();
        pack.format = "bogus".into();
        assert!(pack.validate().is_err());
        let mut pack = amharic_starter_pack();
        pack.bm25_weight = f64::NAN;
        assert!(pack.validate().is_err());
        assert!(TuningPackage::from_json("{}").is_err());
        assert!(TuningPackage::from_json(&"x".repeat(MAX_TUNE_BYTES + 1)).is_err());
    }

    #[test]
    fn fts_query_is_safe_expands_synonyms_and_drops_stopwords() {
        let pack = amharic_starter_pack();
        let query = build_fts_query("ሰላም።እና መጽሐፍ", Some(&pack));
        assert!(query.contains("\"ሰላም\""));
        assert!(query.contains("\"መጽሐፍ\""));
        assert!(!query.contains("\"እና\""));
        assert!(query.contains(" OR "));
        assert!(!query.contains('።'));
        // FTS5 metacharacters never survive raw.
        let hostile = build_fts_query("NEAR(\" OR *)", Some(&TuningPackage::default()));
        assert!(!hostile.contains('*'));
        assert!(!hostile.contains(')'));
    }

    #[test]
    fn router_selects_low_resource_and_media_recipes() {
        let amharic = detect_language("ሰላም");
        let recipe = LanguageRouter::select(&amharic, None);
        assert_eq!(recipe.recipe, "amharic-lexical-first");
        let image = LanguageRouter::select(&amharic, Some(MediaType::Image));
        assert_eq!(image.recipe, "text-image-shared-space");
        let audio = LanguageRouter::select_for_text("hello", Some(MediaType::Audio));
        assert_eq!(audio.recipe, "audio-transcript-then-text");
    }

    #[test]
    fn sandbox_inspection_and_weight_tuning() {
        let ranked = vec![("other.md".to_string(), 0.9), ("am.md".to_string(), 0.2)];
        let case = inspect_match("ሰላም", "am.md", &ranked, 0.5, 5);
        assert_eq!(case.verdict, "low");
        assert_eq!(case.rank, Some(2));
        let report = summarize_cases(std::slice::from_ref(&case), 5, 0.5);
        assert_eq!(report.low_scoring, 1);
        assert_eq!(report.hit_at_k, 1.0);

        let samples = vec![TuningSample {
            expected_id: "expected".to_string(),
            candidates: vec![
                ("expected".to_string(), 1.0, 0.0, 0.0),
                ("noise".to_string(), 0.0, 1.0, 1.0),
            ],
        }];
        let outcome = tune_weights(&samples, &TuningPackage::default());
        assert!(outcome.score >= 0.99);
        assert!(outcome.package.bm25_weight > outcome.package.vector_weight);
        assert_eq!(outcome.evaluated, 125);
    }

    #[test]
    fn language_stats_count_low_resource_texts() {
        let texts = vec!["ሰላም ዓለም", "hybrid retrieval", "መጽሐፍ"];
        let stats = language_stats(&texts);
        assert_eq!(stats.chunks, 3);
        assert_eq!(stats.low_resource, 2);
        assert_eq!(stats.per_language.get("am"), Some(&2));
    }
}
