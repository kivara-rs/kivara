//! Pure-Rust `.docx` extractor (ZIP + WordprocessingML → structured Markdown).
//!
//! No native library, no `unsafe`, no network. The extractor reads only
//! `word/document.xml`, interprets paragraphs, heading styles and tables, and
//! emits Markdown that the existing structure-aware chunker understands.
//!
//! All untrusted inputs are bounded: archive entry count, uncompressed XML
//! size, extracted text length, paragraph count, table count and cell count.
//! A malformed or zip-bomb document fails with a typed [`LoaderError`] instead
//! of exhausting memory.

use std::io::Read;
use std::path::Path;

use crate::error::{KivaraError, LoaderError, Result};

/// Maximum number of ZIP entries accepted in a `.docx` container.
const MAX_ARCHIVE_ENTRIES: usize = 512;
/// Maximum uncompressed size of `word/document.xml` (16 MiB).
const MAX_XML_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum number of paragraphs emitted.
const MAX_PARAGRAPHS: usize = 100_000;
/// Maximum number of tables emitted.
const MAX_TABLES: usize = 10_000;
/// Maximum number of cells in one table row.
const MAX_CELLS_PER_ROW: usize = 256;
/// Maximum characters in one paragraph / cell.
const MAX_PARAGRAPH_CHARS: usize = 200_000;

fn limit(kind: &'static str, bound: impl std::fmt::Display) -> KivaraError {
    KivaraError::Loader(LoaderError::LimitExceeded {
        kind,
        limit: bound.to_string(),
    })
}

fn extraction(message: impl std::fmt::Display) -> KivaraError {
    KivaraError::Loader(LoaderError::Extraction(message.to_string()))
}

/// Local name of a possibly namespace-prefixed XML tag (`w:p` → `p`).
fn local_name(raw: &str) -> &str {
    match raw.rfind(':') {
        Some(index) => &raw[index + 1..],
        None => raw,
    }
}

/// Reads the value of an attribute whose local name is `name`.
fn attr_value(event: &quick_xml::events::BytesStart<'_>, name: &str) -> Option<String> {
    for attribute in event.attributes().flatten() {
        if local_name(attribute.key.as_ref()) == name {
            return Some(attribute.value.into_owned());
        }
    }
    None
}

/// Interprets a WordprocessingML paragraph style as an ATX heading level.
fn heading_level(style: &str) -> Option<usize> {
    let lower = style.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("heading")
        .or_else(|| lower.strip_prefix("headings"))?;
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    let level: usize = digits.parse().ok()?;
    Some(level.clamp(1, 6))
}

/// Escapes a table cell for a Markdown row.
fn table_cell(value: &str) -> String {
    value
        .replace('|', "\\|")
        .replace('\n', " ")
        .trim()
        .to_string()
}

/// Converts a `word/document.xml` byte slice to structured Markdown.
///
/// # Errors
/// Fails on malformed XML, missing document parts, or exceeded resource bounds.
pub fn docx_xml_to_markdown(xml: &[u8], max_text_chars: usize) -> Result<String> {
    use quick_xml::events::Event;
    use quick_xml::reader::Reader;

    if xml.len() as u64 > MAX_XML_BYTES {
        return Err(limit("max_xml_bytes", MAX_XML_BYTES));
    }
    let mut reader = Reader::from_reader(xml);
    reader.config_mut().trim_text(false);
    // Word documents occasionally contain literal ampersands. quick-xml 0.42
    // rejects those by default; tolerating them keeps extraction lossless.
    reader.config_mut().allow_dangling_amp = true;
    let mut buf: Vec<u8> = Vec::new();
    let mut out = String::new();
    let mut paragraph = String::new();
    let mut heading: Option<usize> = None;
    let mut in_text_run = false;
    let mut in_deleted_run = false;
    let mut in_cell = false;
    let mut cell = String::new();
    let mut current_row: Option<Vec<String>> = None;
    let mut table_rows: Vec<Vec<String>> = Vec::new();
    let mut in_table = false;
    let mut paragraphs = 0usize;
    let mut tables = 0usize;

    loop {
        let event = reader
            .read_event_into(&mut buf)
            .map_err(|error| extraction(format!("docx xml: {error}")))?;
        match event {
            Event::Start(ref element) => match local_name(element.name().as_ref()) {
                "p" => {
                    paragraph.clear();
                    heading = None;
                }
                "pStyle" => {
                    if let Some(style) = attr_value(element, "val")
                        && let Some(level) = heading_level(&style)
                    {
                        heading = Some(level);
                    }
                }
                "outlineLvl" => {
                    if let Some(value) = attr_value(element, "val")
                        && let Ok(level) = value.parse::<usize>()
                    {
                        heading = Some((level + 1).clamp(1, 6));
                    }
                }
                "t" => in_text_run = true,
                "delText" => in_deleted_run = true,
                "tbl" => {
                    in_table = true;
                    table_rows.clear();
                }
                "tr" => current_row = Some(Vec::new()),
                "tc" => {
                    in_cell = true;
                    cell.clear();
                }
                _ => {}
            },
            Event::Empty(ref element) => match local_name(element.name().as_ref()) {
                "pStyle" => {
                    if let Some(style) = attr_value(element, "val")
                        && let Some(level) = heading_level(&style)
                    {
                        heading = Some(level);
                    }
                }
                "tab" => push_into(&mut paragraph, &mut cell, in_cell, "\t"),
                "br" | "cr" => push_into(&mut paragraph, &mut cell, in_cell, "\n"),
                _ => {}
            },
            Event::Text(ref text) => {
                if in_text_run && !in_deleted_run {
                    // quick-xml 0.42 splits `&...;` into `GeneralRef` events,
                    // so `Text` is already plain character data.
                    push_into(&mut paragraph, &mut cell, in_cell, text.as_ref());
                }
            }
            Event::GeneralRef(ref reference) => {
                if in_text_run && !in_deleted_run {
                    // `BytesRef` holds the entity body (`amp`, `#x1F600`, ...).
                    // Reconstruct the reference and resolve it via quick-xml's
                    // predefined-entity + numeric-character-ref resolver.
                    let raw = format!("&{};", reference.as_ref());
                    let decoded = quick_xml::escape::unescape(&raw)
                        .map_err(|error| extraction(format!("docx entity: {error}")))?;
                    push_into(&mut paragraph, &mut cell, in_cell, &decoded);
                }
            }
            Event::CData(ref text) => {
                if in_text_run && !in_deleted_run {
                    push_into(&mut paragraph, &mut cell, in_cell, text.as_ref());
                }
            }
            Event::End(ref element) => match local_name(element.name().as_ref()) {
                "t" => in_text_run = false,
                "delText" => in_deleted_run = false,
                "p" => {
                    paragraphs += 1;
                    if paragraphs > MAX_PARAGRAPHS {
                        return Err(limit("max_paragraphs", MAX_PARAGRAPHS));
                    }
                    finish_paragraph(
                        &paragraph,
                        heading,
                        in_cell,
                        &mut cell,
                        &mut out,
                        max_text_chars,
                    )?;
                    paragraph.clear();
                    heading = None;
                }
                "tc" => {
                    in_cell = false;
                    if let Some(row) = current_row.as_mut() {
                        if row.len() >= MAX_CELLS_PER_ROW {
                            return Err(limit("max_cells_per_row", MAX_CELLS_PER_ROW));
                        }
                        row.push(table_cell(&cell));
                    }
                    cell.clear();
                }
                "tr" => {
                    if let Some(row) = current_row.take()
                        && !row.is_empty()
                    {
                        table_rows.push(row);
                    }
                }
                "tbl" => {
                    in_table = false;
                    tables += 1;
                    if tables > MAX_TABLES {
                        return Err(limit("max_tables", MAX_TABLES));
                    }
                    flush_table(&table_rows, &mut out, max_text_chars)?;
                    table_rows.clear();
                }
                _ => {}
            },
            Event::Eof => break,
            _ => {}
        }
        buf.clear();
        if out.chars().count() > max_text_chars {
            return Err(limit("max_text_chars", max_text_chars));
        }
    }
    let _ = in_table;
    Ok(out.trim().to_string())
}

fn push_into(paragraph: &mut String, cell: &mut String, in_cell: bool, text: &str) {
    if paragraph.chars().count() + text.chars().count() > MAX_PARAGRAPH_CHARS
        || cell.chars().count() + text.chars().count() > MAX_PARAGRAPH_CHARS
    {
        return;
    }
    if in_cell {
        cell.push_str(text);
    } else {
        paragraph.push_str(text);
    }
}

fn finish_paragraph(
    paragraph: &str,
    heading: Option<usize>,
    in_cell: bool,
    cell: &mut String,
    out: &mut String,
    max_text_chars: usize,
) -> Result<()> {
    let text = paragraph.trim();
    if text.is_empty() {
        return Ok(());
    }
    if in_cell {
        if !cell.is_empty() {
            cell.push(' ');
        }
        cell.push_str(text);
        return Ok(());
    }
    let mut line = String::with_capacity(text.len() + 8);
    if let Some(level) = heading {
        for _ in 0..level {
            line.push('#');
        }
        line.push(' ');
    }
    line.push_str(text);
    out.push_str(&line);
    out.push_str("\n\n");
    if out.chars().count() > max_text_chars {
        return Err(limit("max_text_chars", max_text_chars));
    }
    Ok(())
}

fn flush_table(rows: &[Vec<String>], out: &mut String, max_text_chars: usize) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0);
    if columns == 0 {
        return Ok(());
    }
    out.push('\n');
    for (index, row) in rows.iter().enumerate() {
        out.push('|');
        for column in 0..columns {
            out.push(' ');
            out.push_str(row.get(column).map_or("", String::as_str));
            out.push_str(" |");
        }
        out.push('\n');
        if index == 0 {
            out.push('|');
            for _ in 0..columns {
                out.push_str(" --- |");
            }
            out.push('\n');
        }
    }
    out.push('\n');
    if out.chars().count() > max_text_chars {
        return Err(limit("max_text_chars", max_text_chars));
    }
    Ok(())
}

/// Extracts a `.docx` file to structured Markdown.
///
/// # Errors
/// Fails on I/O errors, malformed ZIP/XML, a missing `word/document.xml`,
/// or exceeded resource bounds.
pub fn load_docx(path: &Path, max_text_chars: usize) -> Result<String> {
    let bytes = std::fs::read(path)?;
    let cursor = std::io::Cursor::new(bytes);
    let mut archive =
        zip::ZipArchive::new(cursor).map_err(|error| extraction(format!("docx zip: {error}")))?;
    if archive.len() > MAX_ARCHIVE_ENTRIES {
        return Err(limit("max_archive_entries", MAX_ARCHIVE_ENTRIES));
    }
    let mut entry = archive
        .by_name("word/document.xml")
        .map_err(|error| extraction(format!("docx missing word/document.xml: {error}")))?;
    if entry.size() > MAX_XML_BYTES {
        return Err(limit("max_xml_bytes", MAX_XML_BYTES));
    }
    let mut xml = Vec::new();
    entry
        .by_ref()
        .take(MAX_XML_BYTES + 1)
        .read_to_end(&mut xml)?;
    if xml.len() as u64 > MAX_XML_BYTES {
        return Err(limit("max_xml_bytes", MAX_XML_BYTES));
    }
    docx_xml_to_markdown(&xml, max_text_chars)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Release Notes</w:t></w:r></w:p>
    <w:p><w:r><w:t>Version 2.0 ships &amp; improves search.</w:t></w:r></w:p>
    <w:p><w:r><w:t>Deleted</w:t></w:r><w:r><w:delText>DO NOT INDEX</w:delText></w:r></w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>Feature</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Status</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Hybrid</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Shipped</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;

    #[test]
    fn paragraphs_headings_entities_and_tables_become_markdown() {
        let markdown = match docx_xml_to_markdown(XML.as_bytes(), 1_000_000) {
            Ok(markdown) => markdown,
            Err(error) => panic!("{error}"),
        };
        assert!(markdown.starts_with("# Release Notes"));
        assert!(markdown.contains("Version 2.0 ships & improves search."));
        assert!(!markdown.contains("DO NOT INDEX"));
        assert!(markdown.contains("| Feature | Status |"));
        assert!(markdown.contains("| --- | --- |"));
        assert!(markdown.contains("| Hybrid | Shipped |"));
    }

    #[test]
    fn text_limit_is_enforced() {
        assert!(docx_xml_to_markdown(XML.as_bytes(), 10).is_err());
    }

    #[test]
    fn heading_levels_are_clamped() {
        assert_eq!(heading_level("Heading3"), Some(3));
        assert_eq!(heading_level("heading9"), Some(6));
        assert_eq!(heading_level("BodyText"), None);
    }

    #[test]
    fn a_real_docx_zip_is_extracted() {
        let dir = match tempfile::tempdir() {
            Ok(dir) => dir,
            Err(error) => panic!("{error}"),
        };
        let path = dir.path().join("sample.docx");
        {
            let file = match std::fs::File::create(&path) {
                Ok(file) => file,
                Err(error) => panic!("{error}"),
            };
            let mut writer = zip::ZipWriter::new(file);
            let options = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            if let Err(error) = writer.start_file("word/document.xml", options) {
                panic!("{error}");
            }
            if let Err(error) = writer.write_all(XML.as_bytes()) {
                panic!("{error}");
            }
            if let Err(error) = writer.finish() {
                panic!("{error}");
            }
        }
        let markdown = match load_docx(&path, 1_000_000) {
            Ok(markdown) => markdown,
            Err(error) => panic!("{error}"),
        };
        assert!(markdown.contains("# Release Notes"));
        assert!(markdown.contains("| Hybrid | Shipped |"));
    }

    #[test]
    fn missing_document_part_is_a_typed_error() {
        let dir = match tempfile::tempdir() {
            Ok(dir) => dir,
            Err(error) => panic!("{error}"),
        };
        let path = dir.path().join("broken.docx");
        {
            let file = match std::fs::File::create(&path) {
                Ok(file) => file,
                Err(error) => panic!("{error}"),
            };
            let mut writer = zip::ZipWriter::new(file);
            if let Err(error) =
                writer.start_file("other.xml", zip::write::SimpleFileOptions::default())
            {
                panic!("{error}");
            }
            if let Err(error) = writer.write_all(b"<x/>") {
                panic!("{error}");
            }
            if let Err(error) = writer.finish() {
                panic!("{error}");
            }
        }
        assert!(load_docx(&path, 1_000_000).is_err());
    }
}
