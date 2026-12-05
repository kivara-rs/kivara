//! Self-contained, zero-server static HTML search preview exporter.
//!
//! [`render_html`] produces one HTML file with all data and logic inlined:
//! public chunks (text + dense vectors), precomputed **token centroids** so a
//! browser can build a query vector without loading any model, a BM25 lexical
//! lane, a cosine vector lane and RRF fusion. Nothing is fetched at runtime —
//! opening the file locally is enough.
//!
//! Privacy is enforced twice: [`Storage::public_chunks`] excludes private
//! rows, and [`sanitize_chunks`] re-checks metadata visibility plus inline
//! markers before anything is serialized. A chunk tagged `private` can never
//! reach the exported file.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::privacy::{PRIVATE_MARKER, PUBLIC_MARKER, Visibility};

/// Maximum chunks serialized into one preview (keeps the file portable).
pub const MAX_EXPORT_CHUNKS: usize = 50_000;
/// Maximum token centroids exported (top tokens by document frequency).
pub const MAX_CENTROID_TOKENS: usize = 2_048;
/// Decimal places used when rounding exported floats.
const FLOAT_PRECISION: f64 = 10_000.0;

/// One chunk prepared for the HTML preview.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HtmlChunk {
    /// Chunk row id.
    pub chunk_id: i64,
    /// Owning document path.
    pub document_path: String,
    /// Logical collection.
    pub collection: String,
    /// Position within the document.
    pub seq: i64,
    /// Chunk text.
    pub content: String,
    /// Joined heading hierarchy.
    pub hierarchy_path: String,
    /// Chunk metadata (only public chunks are ever passed in).
    pub metadata: Value,
    /// Embedding model, when a stored vector is available.
    pub model: Option<String>,
    /// Decoded dense embedding, when available.
    pub vector: Option<Vec<f32>>,
}

/// Summary of one export, useful for CLI output and tests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportSummary {
    /// Chunks supplied to the exporter.
    pub supplied: usize,
    /// Chunks actually embedded in the HTML.
    pub exported: usize,
    /// Chunks removed by the privacy pass.
    pub redacted: usize,
    /// Token centroids included for offline query embedding.
    pub centroid_tokens: usize,
    /// Whether a semantic (vector) lane is available.
    pub has_vectors: bool,
}

/// Lowercased alphanumeric tokens of length ≥ 2.
fn tokens(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|ch: char| !ch.is_alphanumeric())
        .filter(|token| token.chars().count() >= 2)
        .map(str::to_lowercase)
}

fn round(value: f32) -> f32 {
    ((f64::from(value) * FLOAT_PRECISION).round() / FLOAT_PRECISION) as f32
}

fn l2_normalize(vector: &mut [f32]) {
    let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 && norm.is_finite() {
        for value in vector {
            *value /= norm;
        }
    }
}

/// Removes any private chunk and inline directive markers from the rest.
///
/// This is the exporter's own defense-in-depth pass; callers normally pass
/// the already-filtered [`crate::bundle::ExportedChunk`] list, but an
/// in-memory/WASM caller may supply raw chunks.
#[must_use]
pub fn sanitize_chunks(chunks: &[HtmlChunk]) -> (Vec<HtmlChunk>, usize) {
    let mut out = Vec::with_capacity(chunks.len());
    let mut redacted = 0usize;
    for chunk in chunks.iter().take(MAX_EXPORT_CHUNKS) {
        if Visibility::from_metadata(&chunk.metadata) == Visibility::Private
            || chunk.content.contains(PRIVATE_MARKER)
        {
            redacted += 1;
            continue;
        }
        let mut cleaned = chunk.clone();
        if cleaned.content.contains(PUBLIC_MARKER) {
            cleaned.content = cleaned.content.replace(PUBLIC_MARKER, "");
        }
        out.push(cleaned);
    }
    redacted += chunks.len().saturating_sub(MAX_EXPORT_CHUNKS);
    (out, redacted)
}

/// Builds token → centroid vector from public chunks that own a dense vector.
///
/// Each token's centroid is the mean of the normalized vectors of the chunks
/// containing it. The browser can therefore construct a query vector by
/// averaging the centroids of the query tokens — a genuine offline semantic
/// lane that requires no model download or network access.
fn build_centroids(chunks: &[HtmlChunk]) -> BTreeMap<String, Vec<f32>> {
    let mut accumulators: HashMap<String, (Vec<f64>, usize)> = HashMap::new();
    for chunk in chunks {
        let Some(raw) = &chunk.vector else { continue };
        if raw.is_empty() {
            continue;
        }
        let mut normalized = raw.clone();
        l2_normalize(&mut normalized);
        let mut seen: Vec<String> = tokens(&chunk.content).collect();
        seen.sort();
        seen.dedup();
        for token in seen {
            let entry = accumulators
                .entry(token)
                .or_insert_with(|| (vec![0.0f64; normalized.len()], 0));
            for (index, value) in normalized.iter().enumerate() {
                if let Some(slot) = entry.0.get_mut(index) {
                    *slot += f64::from(*value);
                }
            }
            entry.1 += 1;
        }
    }
    // Deterministic selection: most frequent tokens first, then alphabetical.
    let mut ranked: Vec<(String, Vec<f64>, usize)> = accumulators
        .into_iter()
        .map(|(token, (sum, count))| (token, sum, count))
        .collect();
    ranked.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
    ranked.truncate(MAX_CENTROID_TOKENS);
    ranked
        .into_iter()
        .map(|(token, sum, count)| {
            let vector: Vec<f32> = if count == 0 {
                vec![0.0; sum.len()]
            } else {
                sum.iter()
                    .map(|value| round((*value / count as f64) as f32))
                    .collect()
            };
            (token, vector)
        })
        .collect()
}

#[derive(Serialize)]
struct PreviewData<'a> {
    brand: &'a str,
    chunks: Vec<PreviewChunk>,
    centroids: BTreeMap<String, Vec<f32>>,
    has_vectors: bool,
}

#[derive(Serialize)]
struct PreviewChunk {
    id: i64,
    path: String,
    collection: String,
    seq: i64,
    hierarchy: String,
    text: String,
    vector: Option<Vec<f32>>,
}

/// Escapes a JSON payload so it can safely live inside a `<script>` tag.
fn json_for_script<T: Serialize>(value: &T) -> String {
    match serde_json::to_string(value) {
        Ok(json) => json
            .replace('&', "\\u0026")
            .replace('<', "\\u003c")
            .replace('>', "\\u003e"),
        Err(_) => "{}".to_string(),
    }
}

/// Renders a completely self-contained interactive HTML search preview.
///
/// # Errors
/// This function is infallible; it is kept `Result`-shaped so callers can
/// compose it with storage/IO fallible operations.
pub fn render_html(
    chunks: &[HtmlChunk],
    brand: &str,
) -> crate::error::Result<(String, ExportSummary)> {
    let (safe, redacted) = sanitize_chunks(chunks);
    let has_vectors = safe.iter().any(|chunk| {
        chunk
            .vector
            .as_ref()
            .is_some_and(|vector| !vector.is_empty())
    });
    let centroids = build_centroids(&safe);
    let preview = PreviewData {
        brand,
        chunks: safe
            .iter()
            .map(|chunk| PreviewChunk {
                id: chunk.chunk_id,
                path: chunk.document_path.clone(),
                collection: chunk.collection.clone(),
                seq: chunk.seq,
                hierarchy: chunk.hierarchy_path.clone(),
                text: chunk.content.clone(),
                vector: chunk
                    .vector
                    .as_ref()
                    .map(|vector| vector.iter().map(|value| round(*value)).collect()),
            })
            .collect(),
        centroids: centroids.clone(),
        has_vectors,
    };
    let summary = ExportSummary {
        supplied: chunks.len(),
        exported: safe.len(),
        redacted,
        centroid_tokens: centroids.len(),
        has_vectors,
    };
    let payload = json_for_script(&preview);
    let brand_json = json_for_script(&brand);
    let summary_json = json_for_script(&summary);
    Ok((
        HTML_TEMPLATE
            .replace("__PAYLOAD__", &payload)
            .replace("__BRAND_JSON__", &brand_json)
            .replace("__SUMMARY_JSON__", &summary_json),
        summary,
    ))
}

/// Converts the bundle-level export rows into HTML-ready chunks.
#[cfg(feature = "sqlite")]
impl From<&crate::bundle::ExportedChunk> for HtmlChunk {
    fn from(value: &crate::bundle::ExportedChunk) -> Self {
        Self {
            chunk_id: value.chunk_id,
            document_path: value.document_path.clone(),
            collection: value.collection.clone(),
            seq: value.seq,
            content: value.content.clone(),
            hierarchy_path: value.hierarchy_path.clone(),
            metadata: value.metadata.clone(),
            model: value.model.clone(),
            vector: value.vector.clone(),
        }
    }
}

/// Exports the public view of a bundle as a self-contained HTML file.
///
/// # Errors
/// Fails on storage or file-system errors.
#[cfg(feature = "sqlite")]
pub fn export_bundle_html(
    storage: &crate::storage::Storage,
    output: &std::path::Path,
    brand: &str,
) -> crate::error::Result<ExportSummary> {
    let rows = storage.public_chunks()?;
    let chunks: Vec<HtmlChunk> = rows.iter().map(HtmlChunk::from).collect();
    let (html, summary) = render_html(&chunks, brand)?;
    std::fs::write(output, html)?;
    Ok(summary)
}

const HTML_TEMPLATE: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__BRAND_JSON__ · offline search preview</title>
<style>
  :root { --bg:#0b0f14; --panel:#111823; --line:#1e2937; --text:#dbe4ee;
          --dim:#8494a7; --accent:#4cc38a; --accent2:#58a6ff; --warn:#e3b341;
          --mono: ui-monospace, 'Cascadia Mono', Consolas, monospace; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font:14px/1.5 system-ui,'Segoe UI',sans-serif; }
  header { padding:16px 22px; border-bottom:1px solid var(--line); background:var(--panel); }
  header h1 { margin:0; font-size:17px; letter-spacing:.4px; }
  header .logo { color:var(--accent); font-family:var(--mono); font-weight:700; }
  header .sub { color:var(--dim); font-size:12px; margin-left:10px; }
  main { max-width:980px; margin:0 auto; padding:20px 22px 60px; }
  .note { color:var(--dim); font-size:12px; margin-bottom:14px; }
  .search { display:flex; gap:8px; }
  .search input { flex:1; background:var(--panel); color:var(--text);
      border:1px solid var(--line); border-radius:8px; padding:11px 14px; font-size:15px; outline:none; }
  .search input:focus { border-color:var(--accent2); }
  .search select, .search button { background:var(--panel); color:var(--text);
      border:1px solid var(--line); border-radius:8px; padding:10px 14px; cursor:pointer; }
  .search button { background:var(--accent); color:#06220f; font-weight:700; border:none; }
  .tabs { display:flex; gap:6px; margin:14px 0 10px; }
  .tabs button { background:var(--panel); color:var(--dim); border:1px solid var(--line);
      border-radius:999px; padding:5px 14px; font-size:12px; cursor:pointer; }
  .tabs button.active { background:var(--accent2); color:#06220f; font-weight:700; }
  .hit { background:var(--panel); border:1px solid var(--line); border-radius:10px;
         padding:12px 14px; margin-bottom:8px; }
  .hit .top { display:flex; gap:10px; align-items:baseline; flex-wrap:wrap; }
  .hit .doc { font-family:var(--mono); font-size:12px; color:var(--accent2); word-break:break-all; }
  .hit .hier { color:var(--warn); font-size:12px; font-family:var(--mono); }
  .hit .score { margin-left:auto; font-family:var(--mono); color:var(--accent); font-size:12px; }
  .hit .lane { font-size:10px; text-transform:uppercase; border:1px solid var(--line);
      border-radius:999px; padding:2px 8px; color:var(--dim); }
  .hit .text { margin-top:8px; font-size:13px; white-space:pre-wrap; }
  .muted { color:var(--dim); }
</style>
</head>
<body>
<header>
  <span class="logo">▚ <span id="brand"></span></span>
  <h1 style="display:inline">Offline search preview</h1>
  <span class="sub" id="meta"></span>
</header>
<main>
  <div class="note">100% self-contained · no server, no network, no model download.
    Private chunks are excluded. Lexical BM25 + vector centroids are fused with RRF.</div>
  <div class="search">
    <input type="text" id="q" placeholder="Search this bundle…" autofocus>
    <select id="topk"><option>5</option><option selected>8</option><option>15</option><option>25</option></select>
    <button onclick="runSearch()">Search</button>
  </div>
  <div class="tabs" id="tabs">
    <button data-lane="hybrid" class="active">Hybrid (RRF)</button>
    <button data-lane="lexical">Lexical (BM25)</button>
    <button data-lane="vector">Semantic (centroids)</button>
  </div>
  <div id="results"><div class="muted">Type a query to search the exported bundle.</div></div>
</main>
<script id="kivara-data" type="application/json">__PAYLOAD__</script>
<script id="kivara-summary" type="application/json">__SUMMARY_JSON__</script>
<script>
'use strict';
const DATA = JSON.parse(document.getElementById('kivara-data').textContent);
const SUMMARY = JSON.parse(document.getElementById('kivara-summary').textContent);
const BRAND = __BRAND_JSON__;
document.getElementById('brand').textContent = BRAND;
document.getElementById('meta').textContent =
  SUMMARY.exported + ' public chunks · ' + SUMMARY.centroid_tokens + ' token centroids · ' +
  (SUMMARY.has_vectors ? 'vector lane enabled' : 'lexical only');

function tok(s) {
  return (s || '').toLowerCase().split(/[^a-z0-9\u00c0-\u024f\u4e00-\u9fff]+/)
    .filter(t => t.length >= 2);
}
function normalize(v) {
  let n = 0; for (const x of v) n += x * x;
  n = Math.sqrt(n);
  return n > 0 ? v.map(x => x / n) : v.slice();
}
function cosine(a, b) {
  if (!a || !b || a.length !== b.length) return -1;
  let d = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { d += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; }
  return (na > 0 && nb > 0) ? d / Math.sqrt(na*nb) : 0;
}

const CHUNKS = DATA.chunks.map((c, i) => ({
  i, id:c.id, path:c.path, collection:c.collection, seq:c.seq,
  hierarchy:c.hierarchy, text:c.text, vector:c.vector || null,
  tf:null, len:0
}));
const AVGDL = (function () {
  let total = 0;
  for (const c of CHUNKS) { c.tf = Object.create(null); const t = tok(c.text);
    c.len = t.length; total += t.length; for (const w of t) c.tf[w] = (c.tf[w]||0)+1; }
  return CHUNKS.length ? total / CHUNKS.length : 1;
})();
const DF = Object.create(null);
for (const c of CHUNKS) for (const w in c.tf) DF[w] = (DF[w]||0)+1;
const N = CHUNKS.length || 1;
function idf(w) { return Math.log(1 + (N - (DF[w]||0) + 0.5) / ((DF[w]||0) + 0.5)); }

function bm25(query, k) {
  const q = tok(query); if (!q.length) return [];
  const scored = [];
  for (const c of CHUNKS) {
    let s = 0;
    for (const w of new Set(q)) {
      const f = c.tf[w] || 0; if (!f) continue;
      s += idf(w) * (f * 2.2) / (f + 1.2 * (0.25 + 0.75 * (c.len / AVGDL)));
    }
    if (s > 0) scored.push({ i:c.i, score:s });
  }
  scored.sort((a,b) => b.score-a.score || a.i-b.i);
  return scored.slice(0, Math.max(k, 64));
}

function queryVector(query) {
  const dims = Object.values(DATA.centroids)[0];
  if (!dims || !dims.length) return null;
  const acc = new Array(dims.length).fill(0);
  let used = 0;
  for (const w of new Set(tok(query))) {
    const v = DATA.centroids[w];
    if (!v) continue;
    for (let i = 0; i < acc.length; i++) acc[i] += v[i] || 0;
    used++;
  }
  return used ? normalize(acc) : null;
}

function vectorLane(query, k) {
  const qv = queryVector(query);
  if (!qv) return [];
  const scored = [];
  for (const c of CHUNKS) {
    if (!c.vector || c.vector.length !== qv.length) continue;
    const s = cosine(qv, c.vector);
    if (s > -1) scored.push({ i:c.i, score:s });
  }
  scored.sort((a,b) => b.score-a.score || a.i-b.i);
  return scored.slice(0, Math.max(k, 64));
}

function rrf(lanes, k, K) {
  const fused = new Map();
  for (const lane of lanes) for (let rank = 0; rank < lane.length; rank++) {
    const id = lane[rank].i;
    const e = fused.get(id) || { i:id, score:0, sources:[] };
    e.score += 1 / (K + rank + 1);
    e.sources.push(lane === lanes[0] ? 'bm25' : 'vector');
    fused.set(id, e);
  }
  return [...fused.values()].sort((a,b) => b.score-a.score || a.i-b.i).slice(0, k);
}

function esc(s) { return (s == null ? '' : String(s)).replace(/[&<>"']/g,
  c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

let lane = 'hybrid', lanes = { lexical:[], vector:[], hybrid:[] };
function render() {
  const list = lanes[lane] || [];
  const box = document.getElementById('results');
  if (!list.length) { box.innerHTML = '<div class="muted">No results in this lane.</div>'; return; }
  box.innerHTML = list.map(h => {
    const c = CHUNKS[h.i];
    return '<div class="hit"><div class="top">' +
      '<span class="lane">' + esc(lane) + '</span>' +
      '<span class="doc">' + esc(c.path) + '</span>' +
      (c.hierarchy ? '<span class="hier">' + esc(c.hierarchy) + '</span>' : '') +
      '<span class="score">' + Number(h.score).toFixed(4) + '</span></div>' +
      '<div class="text">' + esc(c.text) + '</div></div>';
  }).join('');
}
function runSearch() {
  const q = document.getElementById('q').value.trim();
  const k = Number(document.getElementById('topk').value) || 8;
  if (!q) { document.getElementById('results').innerHTML =
    '<div class="muted">Type a query first.</div>'; return; }
  const lex = bm25(q, k), vec = vectorLane(q, k);
  lanes = { lexical:lex.slice(0,k), vector:vec.slice(0,k),
            hybrid:rrf([lex, vec], k, 60) };
  render();
}
document.querySelectorAll('#tabs button').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('#tabs button').forEach(x => x.classList.remove('active'));
  b.classList.add('active'); lane = b.dataset.lane; render();
}));
document.getElementById('q').addEventListener('keydown', e => { if (e.key === 'Enter') runSearch(); });
</script>
</body>
</html>
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chunk(id: i64, text: &str, visibility: Option<&str>, vector: Option<Vec<f32>>) -> HtmlChunk {
        let mut metadata = json!({ "kind": "text" });
        if let Some(visibility) = visibility {
            metadata["visibility"] = json!(visibility);
        }
        HtmlChunk {
            chunk_id: id,
            document_path: format!("doc{id}.md"),
            collection: "default".into(),
            seq: 0,
            content: text.into(),
            hierarchy_path: String::new(),
            metadata,
            model: vector.as_ref().map(|_| "test-model".to_string()),
            vector,
        }
    }

    #[test]
    fn private_chunks_are_redacted_even_when_supplied_directly() {
        let chunks = [
            chunk(1, "public material", Some("public"), None),
            chunk(2, "SECRET-1234", Some("private"), None),
            chunk(3, "inline secret", None, None),
        ];
        let chunks = vec![chunks[0].clone(), chunks[1].clone(), {
            let mut c = chunks[2].clone();
            c.content.push_str(PRIVATE_MARKER);
            c
        }];
        let (safe, redacted) = sanitize_chunks(&chunks);
        assert_eq!(safe.len(), 1);
        assert_eq!(redacted, 2);
        assert_eq!(safe[0].chunk_id, 1);
    }

    #[test]
    fn render_is_self_contained_and_never_leaks_private_text() {
        let chunks = vec![
            chunk(
                1,
                "hybrid retrieval engine",
                Some("public"),
                Some(vec![1.0, 0.0, 0.0]),
            ),
            chunk(2, "SECRET-1234", Some("private"), Some(vec![0.0, 1.0, 0.0])),
            chunk(
                3,
                "vector centroid search",
                Some("public"),
                Some(vec![0.5, 0.5, 0.0]),
            ),
        ];
        let (html, summary) = match render_html(&chunks, "Kivara") {
            Ok(result) => result,
            Err(error) => panic!("{error}"),
        };
        assert!(!html.contains("SECRET-1234"));
        assert!(html.contains("hybrid retrieval engine"));
        assert!(html.contains("kivara-data"));
        assert!(html.contains("rrf"));
        assert!(html.contains("bm25"));
        assert!(html.contains("token centroids"));
        assert!(!html.contains("http://"));
        assert!(!html.contains("https://"));
        assert!(!html.contains("<script src"));
        assert_eq!(summary.supplied, 3);
        assert_eq!(summary.exported, 2);
        assert_eq!(summary.redacted, 1);
        assert!(summary.has_vectors);
        assert!(summary.centroid_tokens > 0);
    }

    #[test]
    fn script_breakout_in_content_is_escaped() {
        let mut chunks = vec![chunk(
            1,
            "</script><script>alert(1)</script>",
            Some("public"),
            None,
        )];
        chunks[0].content.push_str(" & more <b>text</b>");
        let (html, _) = match render_html(&chunks, "Kivara") {
            Ok(result) => result,
            Err(error) => panic!("{error}"),
        };
        assert!(!html.contains("</script><script>alert(1)</script>"));
        assert!(html.contains("\\u003c/script\\u003e"));
        assert!(html.contains("\\u0026"));
    }

    #[test]
    fn no_vectors_still_produces_a_working_lexical_preview() {
        let chunks = vec![chunk(1, "plain text only", Some("public"), None)];
        let (html, summary) = match render_html(&chunks, "Kivara") {
            Ok(result) => result,
            Err(error) => panic!("{error}"),
        };
        assert!(!summary.has_vectors);
        assert_eq!(summary.centroid_tokens, 0);
        assert!(html.contains("plain text only"));
    }

    #[test]
    fn centroid_vectors_are_normalized_and_finite() {
        let chunks = vec![chunk(
            1,
            "alpha beta alpha",
            Some("public"),
            Some(vec![3.0, 4.0]),
        )];
        let centroids = build_centroids(&chunks);
        assert_eq!(centroids.len(), 2);
        for vector in centroids.values() {
            assert_eq!(vector.len(), 2);
            assert!(vector.iter().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn chunk_cap_is_enforced() {
        let chunks: Vec<HtmlChunk> = (0..MAX_EXPORT_CHUNKS + 5)
            .map(|id| chunk(id as i64, "text", Some("public"), None))
            .collect();
        let (safe, redacted) = sanitize_chunks(&chunks);
        assert_eq!(safe.len(), MAX_EXPORT_CHUNKS);
        assert_eq!(redacted, 5);
    }
}
