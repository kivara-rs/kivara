//! Phase 9 CLI services: sealed bundles, migration bridges, interactive
//! onboarding and password-protected transparent open.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use kivara_core::importer::{ImportFormat, ImportOptions, read_source};
use kivara_core::storage::Storage;
use kivara_core::{VaultParams, is_sealed, seal_file, unseal_file};
use serde::{Deserialize, Serialize};

/// Header bytes read to detect a sealed bundle.
const HEADER_LEN: usize = 8;

/// Resolves a password from the flag or `KIVARA_PASSWORD`.
fn resolve_password(explicit: Option<&str>) -> Result<String> {
    if let Some(password) = explicit
        && !password.is_empty()
    {
        return Ok(password.to_string());
    }
    match kivara_core::password_from_env() {
        Some(password) => Ok((*password).clone()),
        None => bail!("password required: pass --password or set KIVARA_PASSWORD"),
    }
}

fn is_sealed_path(path: &Path) -> Result<bool> {
    if !path.is_file() {
        return Ok(false);
    }
    let mut file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    use std::io::Read;
    let mut header = [0u8; HEADER_LEN];
    let read = file.read(&mut header)?;
    Ok(is_sealed(&header[..read]))
}

fn open_plaintext_copy(path: &Path, password: &str) -> Result<PathBuf> {
    let mut temporary = path.to_path_buf();
    temporary.set_extension("kiv.open.tmp");
    unseal_file(path, &temporary, password)
        .with_context(|| format!("unseal {}", path.display()))?;
    Ok(temporary)
}

fn reseal_plaintext_copy(
    path: &Path,
    temporary: &Path,
    password: &str,
    fast_kdf: bool,
) -> Result<()> {
    let params = if fast_kdf {
        VaultParams::fast()
    } else {
        VaultParams::default()
    };
    seal_file(temporary, path, password, params)
        .with_context(|| format!("reseal {}", path.display()))?;
    let _ = std::fs::remove_file(temporary);
    let mut wal = temporary.as_os_str().to_os_string();
    wal.push("-wal");
    let _ = std::fs::remove_file(PathBuf::from(wal));
    let mut shm = temporary.as_os_str().to_os_string();
    shm.push("-shm");
    let _ = std::fs::remove_file(PathBuf::from(shm));
    Ok(())
}

/// Runs `f` against a bundle, transparently unsealing and resealing when the
/// file is a password-protected container.
///
/// The plaintext copy is checkpointed, closed and re-encrypted before this
/// function returns, including when `f` fails.
pub(crate) fn with_bundle<T>(
    path: &Path,
    password: Option<&str>,
    fast_kdf: bool,
    f: impl FnOnce(&Storage) -> Result<T>,
) -> Result<T> {
    if !is_sealed_path(path)? {
        let storage = Storage::open(path).with_context(|| format!("open {}", path.display()))?;
        return f(&storage);
    }
    let password = resolve_password(password)?;
    let temporary = open_plaintext_copy(path, &password)?;
    let result = {
        let storage =
            Storage::open(&temporary).with_context(|| format!("open {}", temporary.display()))?;
        let outcome = f(&storage);
        storage.checkpoint()?;
        outcome
    };
    reseal_plaintext_copy(path, &temporary, &password, fast_kdf)?;
    result
}

/// Same as [`with_bundle`] but hands the closure a shared `Arc<Storage>` for
/// long-running servers (Studio, MCP).
pub(crate) fn with_bundle_arc<T>(
    path: &Path,
    password: Option<&str>,
    fast_kdf: bool,
    f: impl FnOnce(Arc<Storage>) -> Result<T>,
) -> Result<T> {
    if !is_sealed_path(path)? {
        let storage =
            Arc::new(Storage::open(path).with_context(|| format!("open {}", path.display()))?);
        return f(storage);
    }
    let password = resolve_password(password)?;
    let temporary = open_plaintext_copy(path, &password)?;
    let result = {
        let storage = Arc::new(
            Storage::open(&temporary).with_context(|| format!("open {}", temporary.display()))?,
        );
        let outcome = f(Arc::clone(&storage));
        if let Some(owned) = Arc::into_inner(storage) {
            owned.checkpoint()?;
        }
        outcome
    };
    reseal_plaintext_copy(path, &temporary, &password, fast_kdf)?;
    result
}

/// `kivara seal`: encrypt a `.kiv` bundle in place into a `.sealed` container.
pub(crate) fn seal_bundle(
    path: &Path,
    output: Option<&Path>,
    password: Option<&str>,
    fast_kdf: bool,
) -> Result<()> {
    if !path.is_file() {
        bail!("bundle not found: {}", path.display());
    }
    let password = resolve_password(password)?;
    let destination = output.map_or_else(
        || {
            let mut name = path.as_os_str().to_os_string();
            name.push(".sealed");
            PathBuf::from(name)
        },
        Path::to_path_buf,
    );
    let params = if fast_kdf {
        VaultParams::fast()
    } else {
        VaultParams::default()
    };
    let info = seal_file(path, &destination, &password, params)
        .with_context(|| format!("seal {}", path.display()))?;
    println!("sealed: {}", destination.display());
    println!("{info}");
    println!(
        "unseal with: kivara unseal {} --output <path>",
        destination.display()
    );
    Ok(())
}

/// `kivara unseal`: authenticate and decrypt a sealed bundle.
pub(crate) fn unseal_bundle(
    path: &Path,
    output: Option<&Path>,
    password: Option<&str>,
) -> Result<()> {
    let password = resolve_password(password)?;
    let destination = output.map_or_else(
        || {
            let mut name = path.as_os_str().to_os_string();
            if name.to_string_lossy().ends_with(".sealed") {
                let truncated = name.to_string_lossy().into_owned();
                return PathBuf::from(truncated.trim_end_matches(".sealed"));
            }
            name.push(".open.kiv");
            PathBuf::from(name)
        },
        Path::to_path_buf,
    );
    let info = unseal_file(path, &destination, &password)
        .with_context(|| format!("unseal {}", path.display()))?;
    println!("unsealed: {}", destination.display());
    println!("{info}");
    Ok(())
}

/// `kivara sanitize`: scan stored chunks and print the trust report.
pub(crate) fn sanitize_bundle(path: &Path, password: Option<&str>) -> Result<()> {
    with_bundle(path, password, false, |storage| {
        let report = storage.sanitize_bundle()?;
        println!("scanned: {}", report.scanned);
        println!("sanitized: {}", report.sanitized);
        println!("flagged chunks: {}", report.flagged);
        println!("audit events: {}", report.findings);
        for event in storage.security_events(10)? {
            println!(
                "  [{}] chunk {:?} {} ({}): {}",
                event.id, event.chunk_id, event.document_path, event.pattern, event.action
            );
        }
        Ok(())
    })
}

/// `kivara import`: migrate JSONL/CSV/ChromaDB records into a `.kiv` bundle.
#[allow(clippy::too_many_arguments)]
pub(crate) fn import_bundle(
    path: &Path,
    sources: &[PathBuf],
    format: Option<&str>,
    collection: Option<&str>,
    text_column: Option<&str>,
    metadata_columns: Option<&str>,
    has_header: bool,
    delimiter: char,
    embedder_choice: Option<&str>,
    password: Option<&str>,
) -> Result<()> {
    let (embedder, backend) = crate::select_embedder(embedder_choice)?;
    println!("embedder: {backend} ({})", embedder.model_name());
    let options = ImportOptions {
        collection: collection.unwrap_or("default").to_string(),
        text_column: text_column.unwrap_or("text").to_string(),
        metadata_columns: metadata_columns
            .unwrap_or("")
            .split(',')
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(str::to_string)
            .collect(),
        has_header,
        delimiter,
        ..ImportOptions::default()
    };
    with_bundle(path, password, false, |storage| {
        let mut all_records = Vec::new();
        for source in sources {
            let detected = match format {
                Some("jsonl" | "ndjson") => Some(ImportFormat::Jsonl),
                Some("csv" | "tsv") => Some(ImportFormat::Csv),
                Some("chroma") => Some(ImportFormat::Chroma),
                Some(other) => bail!("unknown import format: {other} (use jsonl, csv or chroma)"),
                None => ImportFormat::detect(source),
            };
            let records = read_source(source, detected, &options)
                .with_context(|| format!("read {}", source.display()))?;
            println!("{}: {} record(s)", source.display(), records.len());
            all_records.extend(records);
        }
        if all_records.is_empty() {
            println!("nothing to import.");
            return Ok(());
        }
        let format = match format {
            Some("jsonl" | "ndjson") => ImportFormat::Jsonl,
            Some("csv" | "tsv") => ImportFormat::Csv,
            Some("chroma") => ImportFormat::Chroma,
            _ => ImportFormat::detect(&sources[0]).unwrap_or(ImportFormat::Jsonl),
        };
        let adapter = crate::PipelineEmbedder(embedder.clone());
        let summary =
            kivara_core::importer::ingest(storage, &adapter, &all_records, format, &options)?;
        println!(
            "import: {} stored, {} deduplicated, {} vectors",
            summary.stored, summary.deduplicated, summary.vectors_persisted
        );
        Ok(())
    })
}

/// Configuration written by the interactive setup wizard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WizardConfig {
    /// Bundle path.
    pub bundle: String,
    /// Selected language focus.
    pub language: String,
    /// Chosen embedding provider.
    pub provider: String,
    /// Chosen quantization mode.
    pub quantization: String,
}

fn prompt(label: &str, default: &str) -> Result<String> {
    print!("{label} [{default}]: ");
    std::io::stdout().flush()?;
    let mut line = String::new();
    let read = std::io::stdin().read_line(&mut line)?;
    if read == 0 {
        return Ok(default.to_string());
    }
    let answer = line.trim();
    if answer.is_empty() {
        Ok(default.to_string())
    } else {
        Ok(answer.to_string())
    }
}

/// `kivara init --interactive`: guided terminal setup.
pub(crate) fn interactive_init(
    path: &Path,
    quantize: Option<crate::QuantizeMode>,
) -> Result<WizardConfig> {
    println!("Kivara setup — press Enter to accept each default.");
    let default_language = if path.to_string_lossy().contains("amharic") {
        "amharic"
    } else {
        "english"
    };
    let language = prompt(
        "Language focus (english/amharic/chinese/general)",
        default_language,
    )?;
    let provider = prompt("Embedding provider (onnx/gemini/openai/ollama)", "onnx")?;
    let quantize_default = match quantize {
        Some(crate::QuantizeMode::Int8) => "int8",
        Some(crate::QuantizeMode::Binary) | None => "f32",
    };
    let quantization = prompt("Quantization (int8/f32)", quantize_default)?;
    let config = WizardConfig {
        bundle: path.display().to_string(),
        language,
        provider,
        quantization,
    };
    if !matches!(
        config.language.as_str(),
        "english" | "amharic" | "chinese" | "general"
    ) {
        bail!("unknown language focus: {}", config.language);
    }
    if kivara_embed::ProviderKind::parse(&config.provider).is_none() {
        bail!("unknown embedding provider: {}", config.provider);
    }
    if !matches!(config.quantization.as_str(), "int8" | "f32") {
        bail!("unknown quantization: {}", config.quantization);
    }
    let options = kivara_core::storage::Options {
        quantize_int8: config.quantization == "int8",
        max_hnsw_memory_bytes: None,
    };
    let storage = Storage::open_with_options(path, options)
        .with_context(|| format!("open {}", path.display()))?;
    let stats = storage.stats()?;
    let config_path = path.with_extension("kivara.json");
    let json = serde_json::to_string_pretty(&config)?;
    std::fs::write(&config_path, json)
        .with_context(|| format!("write {}", config_path.display()))?;
    println!("Kivara index ready at {}", path.display());
    println!(
        "documents: {} · chunks: {} · schema v{}",
        stats.documents, stats.chunks, stats.schema_version
    );
    println!("configuration: {}", config_path.display());
    println!("next: kivara add {} <files>", path.display());
    Ok(config)
}

/// Opens the default browser for the Studio URL (best effort).
pub(crate) fn open_browser(url: &str) {
    let result = if cfg!(target_os = "windows") {
        std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn()
    } else if cfg!(target_os = "macos") {
        std::process::Command::new("open").arg(url).spawn()
    } else {
        std::process::Command::new("xdg-open").arg(url).spawn()
    };
    if let Err(error) = result {
        eprintln!("(could not open browser automatically: {error})");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sealed_paths_are_detected() {
        let dir = tempfile::tempdir().expect("temp dir");
        let plain = dir.path().join("index.kiv");
        std::fs::write(&plain, b"not sealed").expect("write");
        assert!(!is_sealed_path(&plain).expect("detect plain"));
        let sealed = dir.path().join("index.kiv.sealed");
        seal_file(&plain, &sealed, "password-test", VaultParams::fast()).expect("seal");
        assert!(is_sealed_path(&sealed).expect("detect sealed"));
    }

    #[test]
    fn with_bundle_roundtrips_a_sealed_bundle() {
        let dir = tempfile::tempdir().expect("temp dir");
        let plain = dir.path().join("index.kiv");
        let storage = Storage::open(&plain).expect("open plain");
        storage
            .add_document(
                "doc.md",
                kivara_core::DocKind::Text,
                "doc",
                &[kivara_core::Chunk {
                    seq: 0,
                    content: "sealed bundle content".into(),
                    hierarchy_path: Vec::new(),
                    heading_level: None,
                    char_len: 21,
                    token_estimate: 6,
                    metadata: serde_json::json!({}),
                }],
            )
            .expect("add document");
        drop(storage);
        let sealed = dir.path().join("index.kiv.sealed");
        seal_file(&plain, &sealed, "password-test", VaultParams::fast()).expect("seal");
        std::fs::remove_file(&plain).expect("remove plain");
        let documents = with_bundle(&sealed, Some("password-test"), true, |storage| {
            Ok(storage.stats()?.documents)
        })
        .expect("open sealed");
        assert_eq!(documents, 1);
        assert!(is_sealed_path(&sealed).expect("still sealed"));
        assert!(!dir.path().join("index.kiv.open.tmp").exists());
        assert!(with_bundle(&sealed, Some("wrong-password"), true, |_| Ok(())).is_err());
    }
}
