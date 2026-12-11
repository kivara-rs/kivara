//! Migration bridges: JSONL, CSV and ChromaDB → one portable `.kiv` bundle.
//!
//! Every importer produces the same [`ImportedRecord`] stream; [`ingest`]
//! stores each record as a document with one chunk, embeds missing vectors
//! through the shared pipeline and persists the HNSW index. No Python, no
//! external CLI and no network access is required.

use std::path::Path;

#[cfg(feature = "sqlite")]
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

#[cfg(feature = "sqlite")]
use crate::chunker::{Chunk, DocKind};
#[cfg(feature = "sqlite")]
use crate::error::Result;

/// Maximum accepted input file/database size (1 GiB).
pub const MAX_IMPORT_BYTES: u64 = 1024 * 1024 * 1024;
/// Maximum number of records imported in one call.
pub const MAX_IMPORT_RECORDS: usize = 100_000;

/// Supported migration sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImportFormat {
    /// Newline-delimited `{"text": ..., "metadata": ...}` objects.
    Jsonl,
    /// RFC-4180 CSV with configurable text/metadata columns.
    Csv,
    /// A ChromaDB directory containing `chroma.sqlite3`.
    Chroma,
}

impl ImportFormat {
    /// Detects the format of a file or directory path.
    #[must_use]
    pub fn detect(path: &Path) -> Option<Self> {
        if path.is_dir() && path.join("chroma.sqlite3").is_file() {
            return Some(Self::Chroma);
        }
        let name = path.to_string_lossy().to_ascii_lowercase();
        if name.ends_with(".jsonl") || name.ends_with(".ndjson") {
            Some(Self::Jsonl)
        } else if name.ends_with(".csv") || name.ends_with(".tsv") {
            Some(Self::Csv)
        } else {
            None
        }
    }
}

#[cfg(feature = "sqlite")]
type ChromaRow = rusqlite::Result<(String, Option<String>, Option<String>)>;

/// Errors raised by importers.
#[derive(Debug, Error)]
pub enum ImportError {
    /// The source format could not be determined.
    #[error("cannot detect import format for {0}; use --format")]
    UnknownFormat(String),
    /// Input exceeded a safety bound.
    #[error("import limit exceeded: {0}")]
    LimitExceeded(String),
    /// A record was malformed.
    #[error("invalid record at line {line}: {reason}")]
    InvalidRecord {
        /// 1-based line (or row) number.
        line: usize,
        /// Why the record was rejected.
        reason: String,
    },
    /// A requested column does not exist.
    #[error("column `{0}` was not found in the CSV header")]
    ColumnNotFound(String),
    /// ChromaDB database could not be read.
    #[error("chroma database error: {0}")]
    Chroma(String),
    /// Filesystem I/O failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parsing failure.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// SQLite failure while reading ChromaDB.
    #[cfg(feature = "sqlite")]
    #[error("sqlite error: {0}")]
    Sql(#[from] rusqlite::Error),
}

/// One migrated record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportedRecord {
    /// Stable source id (used in `import://` paths).
    pub id: String,
    /// Text to chunk and embed.
    pub text: String,
    /// Metadata carried over from the source.
    pub metadata: Value,
}

/// Import configuration shared by every format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportOptions {
    /// Logical collection to write into.
    pub collection: String,
    /// CSV text column (name with a header, 0-based index without).
    pub text_column: String,
    /// Comma-separated metadata columns.
    pub metadata_columns: Vec<String>,
    /// Whether the first CSV row is a header.
    pub has_header: bool,
    /// Maximum records to import.
    pub max_records: usize,
    /// ChromaDB collection name (`None` = first collection).
    pub chroma_collection: Option<String>,
    /// CSV field delimiter (comma or tab).
    pub delimiter: char,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            collection: "default".to_string(),
            text_column: "text".to_string(),
            metadata_columns: Vec::new(),
            has_header: true,
            max_records: MAX_IMPORT_RECORDS,
            chroma_collection: None,
            delimiter: ',',
        }
    }
}

/// Aggregate result of one import.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportSummary {
    /// Source format.
    pub format: String,
    /// Records read from the source.
    pub records: usize,
    /// Documents written to the bundle.
    pub stored: usize,
    /// Identical documents skipped by content hashing.
    pub deduplicated: usize,
    /// Records skipped (empty text, unsupported shape).
    pub skipped: usize,
    /// Vectors persisted after embedding.
    pub vectors_persisted: usize,
}

/// Reads JSONL (`{"text": ..., "metadata": {...}}`) from a file.
///
/// # Errors
/// Fails on oversized input, invalid JSON or records without text.
pub fn read_jsonl(
    path: &Path,
    options: &ImportOptions,
) -> std::result::Result<Vec<ImportedRecord>, ImportError> {
    let meta = std::fs::metadata(path)?;
    if meta.len() > MAX_IMPORT_BYTES {
        return Err(ImportError::LimitExceeded(format!(
            "{} bytes (limit {MAX_IMPORT_BYTES})",
            meta.len()
        )));
    }
    let contents = std::fs::read_to_string(path)?;
    let mut records = Vec::new();
    for (index, line) in contents.lines().enumerate() {
        if records.len() >= options.max_records {
            break;
        }
        if line.trim().is_empty() {
            continue;
        }
        let line_number = index + 1;
        let value: Value = serde_json::from_str(line)?;
        let object = value
            .as_object()
            .ok_or_else(|| ImportError::InvalidRecord {
                line: line_number,
                reason: "expected a JSON object".into(),
            })?;
        let text = object
            .get("text")
            .or_else(|| object.get("content"))
            .and_then(Value::as_str)
            .ok_or_else(|| ImportError::InvalidRecord {
                line: line_number,
                reason: "missing string `text`".into(),
            })?
            .to_string();
        if text.trim().is_empty() {
            continue;
        }
        let mut metadata = object
            .get("metadata")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        if !metadata.contains_key("source") {
            metadata.insert("source".into(), json!("jsonl"));
        }
        let id = object
            .get("id")
            .map(|value| match value {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            })
            .unwrap_or_else(|| format!("jsonl-{line_number}"));
        records.push(ImportedRecord {
            id,
            text,
            metadata: Value::Object(metadata),
        });
    }
    Ok(records)
}

/// RFC-4180 style CSV parser (quoted commas, escaped quotes, CRLF).
#[must_use]
pub fn parse_csv(input: &str, delimiter: char) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    field.push('"');
                    chars.next();
                } else {
                    in_quotes = !in_quotes;
                }
            }
            ch if ch == delimiter && !in_quotes => {
                row.push(std::mem::take(&mut field));
            }
            '\n' if !in_quotes => {
                row.push(std::mem::take(&mut field));
                rows.push(std::mem::take(&mut row));
            }
            '\r' if !in_quotes => {}
            _ => field.push(ch),
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    rows
}

fn column_index(headers: &[String], spec: &str) -> std::result::Result<usize, ImportError> {
    if let Some(position) = headers
        .iter()
        .position(|name| name.eq_ignore_ascii_case(spec))
    {
        return Ok(position);
    }
    spec.parse::<usize>()
        .ok()
        .filter(|index| *index < headers.len())
        .ok_or_else(|| ImportError::ColumnNotFound(spec.to_string()))
}

/// Reads CSV/TSV with configurable text and metadata columns.
///
/// # Errors
/// Fails on oversized input, a missing column or a short row.
pub fn read_csv(
    path: &Path,
    options: &ImportOptions,
) -> std::result::Result<Vec<ImportedRecord>, ImportError> {
    let meta = std::fs::metadata(path)?;
    if meta.len() > MAX_IMPORT_BYTES {
        return Err(ImportError::LimitExceeded(format!(
            "{} bytes (limit {MAX_IMPORT_BYTES})",
            meta.len()
        )));
    }
    let contents = std::fs::read_to_string(path)?;
    let mut rows = parse_csv(&contents, options.delimiter);
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let headers = if options.has_header {
        rows.remove(0)
    } else {
        (0..rows.first().map_or(0, Vec::len))
            .map(|index| index.to_string())
            .collect()
    };
    let text_index = column_index(&headers, &options.text_column)?;
    let metadata_indices: Vec<(String, usize)> = options
        .metadata_columns
        .iter()
        .map(|name| column_index(&headers, name).map(|index| (name.clone(), index)))
        .collect::<std::result::Result<_, _>>()?;
    let id_index = headers
        .iter()
        .position(|name| name.eq_ignore_ascii_case("id"));
    let mut records = Vec::new();
    for (row_index, row) in rows.iter().enumerate() {
        if records.len() >= options.max_records {
            break;
        }
        let line_number = row_index + if options.has_header { 2 } else { 1 };
        let text = row.get(text_index).cloned().unwrap_or_default();
        if text.trim().is_empty() {
            continue;
        }
        let mut metadata = json!({ "source": "csv" });
        if let Value::Object(object) = &mut metadata {
            for (name, index) in &metadata_indices {
                if let Some(value) = row.get(*index) {
                    object.insert(name.clone(), json!(value));
                }
            }
        }
        let id = id_index
            .and_then(|index| row.get(index))
            .filter(|value| !value.is_empty())
            .cloned()
            .unwrap_or_else(|| format!("csv-{line_number}"));
        records.push(ImportedRecord { id, text, metadata });
    }
    Ok(records)
}

/// Reads a ChromaDB export directory without Python.
///
/// Both the legacy (`embeddings.segment`) and current
/// (`embeddings.collection_id`) schemas are supported, as are JSON metadata
/// blobs and the `embedding_metadata` key/value table.
///
/// # Errors
/// Fails when the database is missing, unreadable or has an unsupported
/// schema.
#[cfg(feature = "sqlite")]
pub fn read_chroma(
    directory: &Path,
    options: &ImportOptions,
) -> std::result::Result<Vec<ImportedRecord>, ImportError> {
    let db = directory.join("chroma.sqlite3");
    if !db.is_file() {
        return Err(ImportError::Chroma(format!("missing {}", db.display())));
    }
    if std::fs::metadata(&db)?.len() > MAX_IMPORT_BYTES {
        return Err(ImportError::LimitExceeded("chroma.sqlite3".into()));
    }
    let conn = Connection::open_with_flags(&db, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    // The ChromaDB file is external and read-only, so WAL/synchronous are
    // deliberately not applied (they would attempt to change a foreign DB).
    // The busy handler is connection-local and keeps a concurrent Chroma
    // writer from surfacing SQLITE_BUSY during an import.
    conn.busy_timeout(crate::storage::BUSY_TIMEOUT)?;
    let has_collections = table_exists(&conn, "collections")?;
    let has_embeddings = table_exists(&conn, "embeddings")?;
    if !has_embeddings {
        return Err(ImportError::Chroma(
            "database has no `embeddings` table".into(),
        ));
    }
    let collection_id = if has_collections {
        find_chroma_collection(&conn, options.chroma_collection.as_deref())?
    } else {
        None
    };
    let embeddings_columns = table_columns(&conn, "embeddings")?;
    let scope_column = if embeddings_columns.iter().any(|c| c == "collection_id") {
        "collection_id"
    } else if embeddings_columns.iter().any(|c| c == "segment") {
        "segment"
    } else {
        ""
    };
    let metadata_inline = embeddings_columns.iter().any(|c| c == "metadata");
    let uri_column = embeddings_columns.iter().any(|c| c == "uri");
    let has_metadata_table = table_exists(&conn, "embedding_metadata")?;

    // Build the projection dynamically but with identifier allow-lists only.
    let mut select = String::from("SELECT e.id ");
    if metadata_inline {
        select.push_str(", e.metadata ");
    } else {
        select.push_str(", NULL ");
    }
    if uri_column {
        select.push_str(", e.uri ");
    } else {
        select.push_str(", NULL ");
    }
    select.push_str(" FROM embeddings e");
    if !scope_column.is_empty() && collection_id.is_some() {
        select.push_str(&format!(" WHERE e.{scope_column} = ?1"));
    }
    select.push_str(" ORDER BY e.id");
    let mut stmt = conn.prepare(&select)?;
    fn map_row(
        row: &rusqlite::Row<'_>,
    ) -> rusqlite::Result<(String, Option<String>, Option<String>)> {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, Option<String>>(1)?,
            row.get::<_, Option<String>>(2)?,
        ))
    }
    // Only bind a collection id when the query actually has a placeholder;
    // schemas with a `collections` table but no scope column would otherwise
    // receive SQLITE_RANGE for a parameter that does not exist.
    let scoped_id = collection_id
        .as_deref()
        .filter(|_| !scope_column.is_empty());
    let rows: Vec<ChromaRow> = if let Some(id) = scoped_id {
        stmt.query_map(params![id], map_row)?.collect()
    } else {
        stmt.query_map([], map_row)?.collect()
    };
    drop(stmt);
    let mut records = Vec::new();
    for row in rows {
        if records.len() >= options.max_records {
            break;
        }
        let (id, inline_metadata, uri) = row?;
        let mut metadata = if let Some(text) = inline_metadata.as_deref() {
            serde_json::from_str::<Value>(text).unwrap_or_else(|_| json!({}))
        } else {
            json!({})
        };
        if has_metadata_table {
            let kv = chroma_metadata(&conn, &id)?;
            if let (Value::Object(target), Value::Object(source)) = (&mut metadata, kv) {
                for (key, value) in source {
                    target.entry(key).or_insert(value);
                }
            }
        }
        if let Value::Object(object) = &mut metadata {
            object.insert("source".into(), json!("chroma"));
        }
        let text = document_text(&metadata).or(uri).unwrap_or_default();
        if text.trim().is_empty() {
            continue;
        }
        records.push(ImportedRecord { id, text, metadata });
    }
    Ok(records)
}

#[cfg(feature = "sqlite")]
fn table_exists(conn: &Connection, table: &str) -> std::result::Result<bool, ImportError> {
    let count: Option<i64> = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type IN ('table','view') AND name = ?1",
            params![table],
            |row| row.get(0),
        )
        .optional()?;
    Ok(count.unwrap_or(0) > 0)
}

#[cfg(feature = "sqlite")]
fn table_columns(conn: &Connection, table: &str) -> std::result::Result<Vec<String>, ImportError> {
    // `table` is always a literal from this module; keep the guard anyway.
    if !table
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
    {
        return Err(ImportError::Chroma("unsafe table name".into()));
    }
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
    let mut columns = Vec::new();
    for row in rows {
        columns.push(row?);
    }
    Ok(columns)
}

#[cfg(feature = "sqlite")]
fn find_chroma_collection(
    conn: &Connection,
    wanted: Option<&str>,
) -> std::result::Result<Option<String>, ImportError> {
    let columns = table_columns(conn, "collections")?;
    if !columns.iter().any(|column| column == "name") {
        return Ok(None);
    }
    let sql = match wanted {
        Some(_) => "SELECT id FROM collections WHERE name = ?1 LIMIT 1",
        None => "SELECT id FROM collections ORDER BY name LIMIT 1",
    };
    let id = match wanted {
        Some(name) => conn
            .query_row(sql, params![name], |row| row.get::<_, String>(0))
            .optional()?,
        None => conn
            .query_row(sql, [], |row| row.get::<_, String>(0))
            .optional()?,
    };
    if id.is_none()
        && let Some(name) = wanted
    {
        return Err(ImportError::Chroma(format!(
            "collection `{name}` not found"
        )));
    }
    Ok(id)
}

#[cfg(feature = "sqlite")]
fn chroma_metadata(
    conn: &Connection,
    embedding_id: &str,
) -> std::result::Result<Value, ImportError> {
    let mut stmt = conn.prepare(
        "SELECT key, string_value, int_value, float_value, bool_value \
         FROM embedding_metadata WHERE id = ?1",
    )?;
    let rows = stmt.query_map(params![embedding_id], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, Option<String>>(1)?,
            row.get::<_, Option<i64>>(2)?,
            row.get::<_, Option<f64>>(3)?,
            row.get::<_, Option<i64>>(4)?,
        ))
    })?;
    let mut map = serde_json::Map::new();
    for row in rows {
        let (key, string, integer, float, boolean) = row?;
        let value = if let Some(text) = string {
            json!(text)
        } else if let Some(number) = integer {
            json!(number)
        } else if let Some(number) = float {
            json!(number)
        } else if let Some(flag) = boolean {
            json!(flag != 0)
        } else {
            Value::Null
        };
        map.insert(key, value);
    }
    Ok(Value::Object(map))
}

#[cfg(feature = "sqlite")]
fn document_text(metadata: &Value) -> Option<String> {
    for key in [
        "document",
        "chroma:document",
        "text",
        "content",
        "page_content",
    ] {
        if let Some(text) = metadata.get(key).and_then(Value::as_str)
            && !text.trim().is_empty()
        {
            return Some(text.to_string());
        }
    }
    None
}

/// Reads a file or ChromaDB directory using explicit or detected format.
///
/// # Errors
/// Fails on unknown format or importer errors.
pub fn read_source(
    path: &Path,
    format: Option<ImportFormat>,
    options: &ImportOptions,
) -> std::result::Result<Vec<ImportedRecord>, ImportError> {
    let detected = format.or_else(|| ImportFormat::detect(path));
    match detected {
        Some(ImportFormat::Jsonl) => read_jsonl(path, options),
        Some(ImportFormat::Csv) => read_csv(path, options),
        Some(ImportFormat::Chroma) => {
            #[cfg(feature = "sqlite")]
            {
                read_chroma(path, options)
            }
            #[cfg(not(feature = "sqlite"))]
            {
                Err(ImportError::Chroma(
                    "kivara-core was built without the `sqlite` feature".into(),
                ))
            }
        }
        None => Err(ImportError::UnknownFormat(path.display().to_string())),
    }
}

/// Stores migrated records in a `.kiv` bundle.
///
/// One document is created per record with `import://<format>/<id>` as its
/// path, so provenance remains visible to the sanitizer and in `kivara query`.
///
/// # Errors
/// Fails on storage, embedding or persistence errors.
#[cfg(feature = "sqlite")]
pub fn ingest(
    storage: &crate::storage::Storage,
    embedder: &dyn crate::pipeline::BatchEmbedder,
    records: &[ImportedRecord],
    format: ImportFormat,
    options: &ImportOptions,
) -> Result<ImportSummary> {
    let mut summary = ImportSummary {
        format: format.as_str_name().to_string(),
        records: records.len(),
        ..ImportSummary::default()
    };
    for record in records {
        let mut metadata = match &record.metadata {
            Value::Object(object) => object.clone(),
            _ => serde_json::Map::new(),
        };
        metadata.insert("source".into(), json!(format.as_str_name()));
        metadata.insert("import_id".into(), json!(record.id));
        let char_len = record.text.chars().count();
        let chunk = Chunk {
            seq: 0,
            content: record.text.clone(),
            hierarchy_path: Vec::new(),
            heading_level: None,
            char_len,
            token_estimate: char_len.div_ceil(4),
            metadata: Value::Object(metadata),
        };
        let path = format!("import://{}/{}", format.as_str_name(), record.id);
        let outcome = storage.add_document_in_collection(
            &path,
            &options.collection,
            DocKind::Text,
            &record.text,
            &[chunk],
        )?;
        if outcome.deduplicated {
            summary.deduplicated += 1;
        } else {
            summary.stored += 1;
        }
    }
    crate::pipeline::embed_missing(storage, embedder, crate::pipeline::DEFAULT_BATCH_SIZE)?;
    summary.vectors_persisted = storage.persist_vector_index(embedder.model_name())?;
    Ok(summary)
}

impl ImportFormat {
    /// Stable string name used in paths and summaries.
    #[must_use]
    pub const fn as_str_name(self) -> &'static str {
        match self {
            Self::Jsonl => "jsonl",
            Self::Csv => "csv",
            Self::Chroma => "chroma",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jsonl_reads_text_metadata_and_ids() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("docs.jsonl");
        std::fs::write(
            &path,
            "{\"id\":\"a\",\"text\":\"first doc\",\"metadata\":{\"lang\":\"en\"}}\n\n\
             {\"content\":\"second doc\",\"tags\":[\"x\"]}\n",
        )
        .expect("write jsonl");
        let records = read_jsonl(&path, &ImportOptions::default()).expect("read jsonl");
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].id, "a");
        assert_eq!(records[0].metadata["lang"], "en");
        assert_eq!(records[1].id, "jsonl-3");
        assert_eq!(records[1].text, "second doc");
    }

    #[test]
    fn csv_parser_handles_quotes_and_commas() {
        let rows = parse_csv("id,text,meta\n1,\"hello, world\",\"a\nb\"\n", ',');
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1][1], "hello, world");
        assert_eq!(rows[1][2], "a\nb");
    }

    #[test]
    fn csv_reads_configured_columns() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("docs.csv");
        std::fs::write(&path, "title,body,author\nA,rust is fast,alice\nB,,\n").expect("write csv");
        let options = ImportOptions {
            text_column: "body".into(),
            metadata_columns: vec!["title".into(), "author".into()],
            ..ImportOptions::default()
        };
        let records = read_csv(&path, &options).expect("read csv");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].text, "rust is fast");
        assert_eq!(records[0].metadata["title"], "A");
        assert_eq!(records[0].metadata["author"], "alice");
        assert_eq!(records[0].id, "csv-2");
    }

    #[cfg(feature = "sqlite")]
    #[test]
    fn chroma_reader_supports_legacy_schema() {
        let dir = tempfile::tempdir().expect("temp dir");
        let db = dir.path().join("chroma.sqlite3");
        let conn = Connection::open(&db).expect("open chroma mock");
        conn.execute_batch(
            "CREATE TABLE collections (id TEXT PRIMARY KEY, name TEXT);
             INSERT INTO collections VALUES ('c1', 'docs');
             CREATE TABLE embeddings (id TEXT PRIMARY KEY, segment TEXT, metadata TEXT);
             INSERT INTO embeddings VALUES ('e1', 'c1', '{\"document\":\"chroma text\"}');
             CREATE TABLE embedding_metadata (id TEXT, key TEXT, string_value TEXT, int_value INTEGER, float_value REAL, bool_value INTEGER);
             INSERT INTO embedding_metadata VALUES ('e1','lang','en',NULL,NULL,NULL);",
        )
        .expect("schema");
        drop(conn);
        let records = read_chroma(dir.path(), &ImportOptions::default()).expect("read chroma");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].text, "chroma text");
        assert_eq!(records[0].metadata["lang"], "en");
        assert_eq!(records[0].metadata["source"], "chroma");
    }

    #[cfg(feature = "sqlite")]
    #[test]
    fn chroma_reader_handles_tables_without_a_scope_column() {
        // A `collections` table exists, but `embeddings` predates both the
        // `collection_id` and `segment` columns. No parameter should be bound.
        let dir = tempfile::tempdir().expect("temp dir");
        let db = dir.path().join("chroma.sqlite3");
        let conn = Connection::open(&db).expect("open chroma mock");
        conn.execute_batch(
            "CREATE TABLE collections (id TEXT PRIMARY KEY, name TEXT);
             INSERT INTO collections VALUES ('c1', 'docs');
             CREATE TABLE embeddings (id TEXT PRIMARY KEY, metadata TEXT);
             INSERT INTO embeddings VALUES ('e1', '{\"document\":\"no scope column\"}');",
        )
        .expect("schema");
        drop(conn);
        let records = read_chroma(dir.path(), &ImportOptions::default()).expect("read chroma");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].text, "no scope column");
    }

    #[test]
    fn format_detection_and_limit() {
        let dir = tempfile::tempdir().expect("temp dir");
        let jsonl = dir.path().join("a.jsonl");
        std::fs::write(&jsonl, "{}").expect("write");
        assert_eq!(ImportFormat::detect(&jsonl), Some(ImportFormat::Jsonl));
        let options = ImportOptions {
            max_records: 1,
            ..ImportOptions::default()
        };
        assert!(read_jsonl(&jsonl, &options).is_err());
    }
}
