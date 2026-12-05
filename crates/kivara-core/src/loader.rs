//! Multi-format document loading: PDF, HTML, source code and plain text.
//!
//! [`detect_format`] classifies a path by extension, [`load_file`] extracts
//! clean text (PDF via `pdf-extract`, HTML via `htmd` → Markdown), and
//! [`collect_files`] walks directories for ingestion with hidden-directory
//! and build-artifact pruning.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::chunker::DocKind;
use crate::error::{KivaraError, LoaderError, Result};

/// Resource bounds protecting ingestion from malformed, zip-bomb or
/// pathologically large inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IngestLimits {
    /// Maximum on-disk file size accepted (default 50 MB).
    pub max_file_bytes: u64,
    /// Maximum extracted text length in Unicode characters (default 8M).
    pub max_text_chars: usize,
    /// Maximum chunks derived from a single document (default 4096).
    pub max_chunks_per_document: usize,
}

impl Default for IngestLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: 50 * 1024 * 1024,
            max_text_chars: 8_000_000,
            max_chunks_per_document: 4096,
        }
    }
}

/// File formats Kivara knows how to load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceFormat {
    /// Markdown (`.md`, `.markdown`, `.mdx`).
    Markdown,
    /// Plain text (`.txt` and unknown text extensions).
    PlainText,
    /// PDF document (`.pdf`), feature `pdf`.
    Pdf,
    /// HTML document (`.html`, `.htm`, `.xhtml`), feature `html`.
    Html,
    /// Office Open XML Word document (`.docx`), feature `docx`.
    Docx,
    /// Source code (`.rs`, `.py`, `.ts`, `.js`, `.go`, ...).
    Code,
}

impl SourceFormat {
    /// Canonical string used in progress output.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Markdown => "markdown",
            Self::PlainText => "text",
            Self::Pdf => "pdf",
            Self::Html => "html",
            Self::Docx => "docx",
            Self::Code => "code",
        }
    }
}

/// Programming languages recognized for code-aware chunking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodeLang {
    /// Rust (`.rs`).
    Rust,
    /// Python (`.py`).
    Python,
    /// TypeScript (`.ts`, `.tsx`, `.mts`).
    TypeScript,
    /// JavaScript (`.js`, `.jsx`, `.mjs`, `.cjs`).
    JavaScript,
    /// Go (`.go`).
    Go,
    /// Java (`.java`).
    Java,
    /// C (`.c`, `.h`).
    C,
    /// C++ (`.cc`, `.cpp`, `.cxx`, `.hpp`, `.hxx`).
    Cpp,
    /// C# (`.cs`).
    CSharp,
    /// Ruby (`.rb`).
    Ruby,
    /// Shell (`.sh`, `.bash`, `.zsh`).
    Shell,
}

impl CodeLang {
    /// Maps a file extension (without dot) to a language.
    #[must_use]
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext {
            "rs" => Some(Self::Rust),
            "py" => Some(Self::Python),
            "ts" | "tsx" | "mts" => Some(Self::TypeScript),
            "js" | "jsx" | "mjs" | "cjs" => Some(Self::JavaScript),
            "go" => Some(Self::Go),
            "java" => Some(Self::Java),
            "c" | "h" => Some(Self::C),
            "cc" | "cpp" | "cxx" | "hpp" | "hxx" => Some(Self::Cpp),
            "cs" => Some(Self::CSharp),
            "rb" => Some(Self::Ruby),
            "sh" | "bash" | "zsh" => Some(Self::Shell),
            _ => None,
        }
    }

    /// Canonical language name stored in chunk metadata.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Python => "python",
            Self::TypeScript => "typescript",
            Self::JavaScript => "javascript",
            Self::Go => "go",
            Self::Java => "java",
            Self::C => "c",
            Self::Cpp => "cpp",
            Self::CSharp => "csharp",
            Self::Ruby => "ruby",
            Self::Shell => "shell",
        }
    }
}

/// A document extracted to plain text, ready for chunking.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedDocument {
    /// Path the document was loaded from.
    pub source: PathBuf,
    /// Detected format.
    pub format: SourceFormat,
    /// Chunker kind to use for this document.
    pub doc_kind: DocKind,
    /// Extracted text.
    pub text: String,
    /// Language tag for code documents.
    pub language: Option<&'static str>,
}

/// Classifies a path by file extension; unknown extensions fall back to
/// plain text (which fails cleanly on binary content).
#[must_use]
pub fn detect_format(path: &Path) -> SourceFormat {
    let ext = path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("md") | Some("markdown") | Some("mdx") => SourceFormat::Markdown,
        Some("pdf") => SourceFormat::Pdf,
        Some("html") | Some("htm") | Some("xhtml") => SourceFormat::Html,
        Some("docx") => SourceFormat::Docx,
        Some(ext) if CodeLang::from_extension(ext).is_some() => SourceFormat::Code,
        _ => SourceFormat::PlainText,
    }
}

/// Whether the extension is ingestible by [`collect_files`].
#[must_use]
pub fn supported_extension(ext: &str) -> bool {
    matches!(
        ext,
        "md" | "markdown" | "mdx" | "txt" | "text" | "pdf" | "html" | "htm" | "xhtml" | "docx"
    ) || CodeLang::from_extension(ext).is_some()
}

/// Loads one file with [`IngestLimits::default`] resource bounds.
///
/// # Errors
/// Fails on I/O errors, unsupported-feature formats, extractor failures or
/// exceeded resource limits.
pub fn load_file(path: &Path) -> Result<LoadedDocument> {
    load_file_with_limits(path, &IngestLimits::default())
}

/// Loads one file with explicit resource bounds.
///
/// On-disk size is checked before any read; extracted text length is checked
/// after extraction, so a malformed or zip-bomb document cannot exhaust RAM.
///
/// # Errors
/// Fails on I/O errors, unsupported-feature formats, extractor failures or
/// exceeded resource limits.
pub fn load_file_with_limits(path: &Path, limits: &IngestLimits) -> Result<LoadedDocument> {
    if let Ok(metadata) = std::fs::metadata(path)
        && metadata.len() > limits.max_file_bytes
    {
        return Err(KivaraError::Loader(LoaderError::LimitExceeded {
            kind: "max_file_bytes",
            limit: limits.max_file_bytes.to_string(),
        }));
    }
    let document = match detect_format(path) {
        SourceFormat::Pdf => load_pdf(path),
        SourceFormat::Html => load_html(path),
        SourceFormat::Docx => load_docx(path, limits.max_text_chars),
        SourceFormat::Code => load_code(path),
        SourceFormat::Markdown => {
            let text = std::fs::read_to_string(path)?;
            Ok(LoadedDocument {
                source: path.to_path_buf(),
                format: SourceFormat::Markdown,
                doc_kind: DocKind::Markdown,
                text,
                language: None,
            })
        }
        SourceFormat::PlainText => {
            let text = std::fs::read_to_string(path)?;
            Ok(LoadedDocument {
                source: path.to_path_buf(),
                format: SourceFormat::PlainText,
                doc_kind: DocKind::Text,
                text,
                language: None,
            })
        }
    }?;
    if document.text.chars().count() > limits.max_text_chars {
        return Err(KivaraError::Loader(LoaderError::LimitExceeded {
            kind: "max_text_chars",
            limit: limits.max_text_chars.to_string(),
        }));
    }
    Ok(document)
}

fn load_pdf(path: &Path) -> Result<LoadedDocument> {
    #[cfg(not(feature = "pdf"))]
    {
        let _ = path;
        return Err(KivaraError::Loader(LoaderError::FeatureDisabled {
            feature: "pdf",
            format: "PDF",
        }));
    }
    #[cfg(feature = "pdf")]
    {
        let text = pdf_extract::extract_text(path)
            .map_err(|error| LoaderError::Extraction(format!("pdf: {error}")))?;
        Ok(LoadedDocument {
            source: path.to_path_buf(),
            format: SourceFormat::Pdf,
            doc_kind: DocKind::Text,
            text,
            language: None,
        })
    }
}

fn load_docx(path: &Path, max_text_chars: usize) -> Result<LoadedDocument> {
    #[cfg(not(feature = "docx"))]
    {
        let _ = (path, max_text_chars);
        return Err(KivaraError::Loader(LoaderError::FeatureDisabled {
            feature: "docx",
            format: "DOCX",
        }));
    }
    #[cfg(feature = "docx")]
    {
        let text = crate::docx::load_docx(path, max_text_chars)?;
        Ok(LoadedDocument {
            source: path.to_path_buf(),
            format: SourceFormat::Docx,
            doc_kind: DocKind::Markdown,
            text,
            language: None,
        })
    }
}

fn load_html(path: &Path) -> Result<LoadedDocument> {
    #[cfg(not(feature = "html"))]
    {
        let _ = path;
        return Err(KivaraError::Loader(LoaderError::FeatureDisabled {
            feature: "html",
            format: "HTML",
        }));
    }
    #[cfg(feature = "html")]
    {
        let html = std::fs::read_to_string(path)?;
        let markdown = htmd::convert(&html)
            .map_err(|error| LoaderError::Extraction(format!("html: {error}")))?;
        Ok(LoadedDocument {
            source: path.to_path_buf(),
            format: SourceFormat::Html,
            doc_kind: DocKind::Markdown,
            text: markdown,
            language: None,
        })
    }
}

fn load_code(path: &Path) -> Result<LoadedDocument> {
    let ext = path
        .extension()
        .and_then(|ext| ext.to_str())
        .and_then(CodeLang::from_extension);
    let Some(language) = ext else {
        return Err(KivaraError::Loader(LoaderError::Extraction(
            "unknown code language".into(),
        )));
    };
    let text = std::fs::read_to_string(path)?;
    Ok(LoadedDocument {
        source: path.to_path_buf(),
        format: SourceFormat::Code,
        doc_kind: DocKind::Code,
        text,
        language: Some(language.as_str()),
    })
}

/// Collects ingestible files under `root`.
///
/// With `recursive` the walk descends into subdirectories. Hidden entries,
/// `target` and `node_modules` are pruned; only files with a supported
/// extension are returned. The result is sorted for deterministic ingestion.
///
/// # Errors
/// Fails when `root` is not a directory.
pub fn collect_files(root: &Path, recursive: bool) -> Result<Vec<PathBuf>> {
    if !root.is_dir() {
        return Err(KivaraError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{} is not a directory", root.display()),
        )));
    }
    let max_depth = if recursive { usize::MAX } else { 1 };
    // Never follow symlinks during traversal, and additionally verify each
    // file's canonical path stays inside the requested root (blocks link
    // escapes to arbitrary locations on the filesystem).
    let canonical_root = root.canonicalize().map_err(KivaraError::Io)?;
    let walker = walkdir::WalkDir::new(root)
        .max_depth(max_depth)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| !is_ignored_entry(entry));
    let mut skipped_outside = 0usize;
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in walker {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                tracing::debug!(%error, "skipping unreadable path during directory scan");
                continue;
            }
        };
        if !entry.file_type().is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy();
        if name.starts_with('.') {
            continue;
        }
        let Some(ext) = entry.path().extension().and_then(|ext| ext.to_str()) else {
            continue;
        };
        if supported_extension(&ext.to_ascii_lowercase()) {
            // Canonical-path containment: symlinks or junctions escaping the
            // requested root are rejected, never followed.
            match entry.path().canonicalize() {
                Ok(canonical) if canonical.starts_with(&canonical_root) => {
                    files.push(entry.into_path());
                }
                _ => skipped_outside += 1,
            }
        }
    }
    if skipped_outside > 0 {
        tracing::warn!(
            count = skipped_outside,
            "skipped path(s) escaping the ingestion root"
        );
    }
    files.sort();
    Ok(files)
}

fn is_ignored_entry(entry: &walkdir::DirEntry) -> bool {
    if entry.depth() == 0 {
        return false;
    }
    let name = entry.file_name().to_string_lossy();
    if name.starts_with('.') {
        return true;
    }
    if entry.file_type().is_dir() && matches!(name.as_ref(), "target" | "node_modules") {
        return true;
    }
    false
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
    fn extension_detection_covers_all_formats() {
        assert_eq!(detect_format(Path::new("a/b.md")), SourceFormat::Markdown);
        assert_eq!(
            detect_format(Path::new("README.MDX")),
            SourceFormat::Markdown
        );
        assert_eq!(
            detect_format(Path::new("notes.txt")),
            SourceFormat::PlainText
        );
        assert_eq!(detect_format(Path::new("paper.pdf")), SourceFormat::Pdf);
        assert_eq!(detect_format(Path::new("page.HTML")), SourceFormat::Html);
        assert_eq!(detect_format(Path::new("main.rs")), SourceFormat::Code);
        assert_eq!(
            detect_format(Path::new("app.component.tsx")),
            SourceFormat::Code
        );
        assert_eq!(
            detect_format(Path::new("unknown.xyz")),
            SourceFormat::PlainText
        );
    }

    #[test]
    fn code_language_mapping() {
        assert_eq!(CodeLang::from_extension("rs"), Some(CodeLang::Rust));
        assert_eq!(CodeLang::from_extension("py"), Some(CodeLang::Python));
        assert_eq!(CodeLang::from_extension("go"), Some(CodeLang::Go));
        assert_eq!(CodeLang::from_extension("cpp"), Some(CodeLang::Cpp));
        assert_eq!(CodeLang::from_extension("sh"), Some(CodeLang::Shell));
        assert_eq!(CodeLang::from_extension("docx"), None);
        assert_eq!(CodeLang::Rust.as_str(), "rust");
    }

    #[test]
    fn load_markdown_and_code_files() {
        let dir = expect_ok(tempfile::tempdir());
        let md = dir.path().join("doc.md");
        std::fs::write(&md, "# Title\nbody").expect("write md");
        let md_doc = expect_ok(load_file(&md));
        assert_eq!(md_doc.doc_kind, DocKind::Markdown);
        assert!(md_doc.text.contains("# Title"));

        let py = dir.path().join("script.py");
        std::fs::write(&py, "def main():\n    pass").expect("write py");
        let py_doc = expect_ok(load_file(&py));
        assert_eq!(py_doc.doc_kind, DocKind::Code);
        assert_eq!(py_doc.language, Some("python"));
    }

    #[test]
    fn load_html_converts_to_markdown() {
        let dir = expect_ok(tempfile::tempdir());
        let html = dir.path().join("page.html");
        std::fs::write(
            &html,
            "<html><body><h1>Kivara Title</h1><p> ingestion body text </p></body></html>",
        )
        .expect("write html");
        let doc = expect_ok(load_file(&html));
        assert_eq!(doc.format, SourceFormat::Html);
        assert_eq!(doc.doc_kind, DocKind::Markdown);
        assert!(doc.text.contains("Kivara Title"), "converted: {}", doc.text);
        assert!(doc.text.contains("ingestion body text"));
    }

    #[test]
    fn binary_plain_text_fails_cleanly() {
        let dir = expect_ok(tempfile::tempdir());
        let bin = dir.path().join("blob.dat");
        std::fs::write(&bin, [0u8, 159, 146, 150]).expect("write binary");
        assert!(
            load_file(&bin).is_err(),
            "invalid UTF-8 must surface as an error"
        );
    }

    #[test]
    fn collect_files_walks_filters_and_sorts() {
        let dir = expect_ok(tempfile::tempdir());
        let root = dir.path();
        std::fs::write(root.join("b.md"), "x").expect("write");
        std::fs::write(root.join("a.py"), "x").expect("write");
        std::fs::write(root.join("skip.dat"), "x").expect("write");
        std::fs::write(root.join(".hidden.md"), "x").expect("write");
        std::fs::create_dir_all(root.join("nested/deep")).expect("mkdir");
        std::fs::write(root.join("nested/c.md"), "x").expect("write");
        std::fs::create_dir_all(root.join("target")).expect("mkdir");
        std::fs::write(root.join("target/artifact.md"), "x").expect("write");
        std::fs::create_dir_all(root.join("node_modules")).expect("mkdir");
        std::fs::write(root.join("node_modules/pkg.md"), "x").expect("write");

        let flat = expect_ok(collect_files(root, false));
        assert_eq!(flat.len(), 2, "flat scan sees only the top level: {flat:?}");

        let recursive = expect_ok(collect_files(root, true));
        let names: Vec<String> = recursive
            .iter()
            .map(|path| {
                path.strip_prefix(root)
                    .expect("prefix")
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();
        assert_eq!(
            names,
            vec![
                String::from("a.py"),
                String::from("b.md"),
                String::from("nested/c.md")
            ],
            "recursive scan must be sorted, pruned and filtered"
        );
    }

    #[test]
    fn collect_files_rejects_non_directories() {
        let dir = expect_ok(tempfile::tempdir());
        let file = dir.path().join("f.md");
        std::fs::write(&file, "x").expect("write");
        assert!(collect_files(&file, true).is_err());
    }

    #[test]
    fn oversized_file_is_rejected_by_limits() {
        let dir = expect_ok(tempfile::tempdir());
        let path = dir.path().join("big.md");
        std::fs::write(&path, "this document is larger than sixteen bytes").expect("write");
        let limits = IngestLimits {
            max_file_bytes: 16,
            ..IngestLimits::default()
        };
        let error = load_file_with_limits(&path, &limits).expect_err("limit exceeded");
        assert!(
            matches!(
                error,
                KivaraError::Loader(LoaderError::LimitExceeded {
                    kind: "max_file_bytes",
                    ..
                })
            ),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn oversized_text_is_rejected_by_limits() {
        let dir = expect_ok(tempfile::tempdir());
        let path = dir.path().join("large.md");
        std::fs::write(&path, "a b c d e f g h i j").expect("write");
        let limits = IngestLimits {
            max_text_chars: 5,
            ..IngestLimits::default()
        };
        let error = load_file_with_limits(&path, &limits).expect_err("limit exceeded");
        assert!(matches!(
            error,
            KivaraError::Loader(LoaderError::LimitExceeded {
                kind: "max_text_chars",
                ..
            })
        ));
    }

    #[test]
    fn symlinked_file_outside_root_is_rejected() {
        let root = expect_ok(tempfile::tempdir());
        let outside = expect_ok(tempfile::tempdir());
        std::fs::write(outside.path().join("secret.md"), "outside secret").expect("write");
        let link = root.path().join("escape.md");

        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_file(outside.path().join("secret.md"), &link)
                .expect("create file symlink");
        }
        #[cfg(not(windows))]
        {
            std::os::unix::fs::symlink(outside.path().join("secret.md"), &link)
                .expect("create symlink");
        }

        let files = expect_ok(collect_files(root.path(), false));
        assert!(
            files.is_empty(),
            "a symlink pointing outside the root must be rejected: {files:?}"
        );
    }

    #[test]
    fn symlinked_directory_outside_root_is_not_followed() {
        let root = expect_ok(tempfile::tempdir());
        let outside = expect_ok(tempfile::tempdir());
        std::fs::write(outside.path().join("nested.md"), "nested secret").expect("write");
        let link_dir = root.path().join("escape_dir");

        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_dir(outside.path(), &link_dir)
                .expect("create dir symlink");
        }
        #[cfg(not(windows))]
        {
            std::os::unix::fs::symlink(outside.path(), &link_dir).expect("create dir symlink");
        }

        let files = expect_ok(collect_files(root.path(), true));
        assert!(
            files.is_empty(),
            "a symlinked directory must not be traversed: {files:?}"
        );
    }

    #[test]
    fn limits_default_values_are_sane() {
        let limits = IngestLimits::default();
        assert_eq!(limits.max_file_bytes, 50 * 1024 * 1024);
        assert_eq!(limits.max_text_chars, 8_000_000);
        assert_eq!(limits.max_chunks_per_document, 4096);
    }
}
