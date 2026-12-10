//! `kivara bench`: structured performance benchmarks over a deterministic
//! synthetic corpus — ingestion throughput, embedding, HNSW build,
//! p50/p95/p99 latency for every retrieval lane, and measured quantization
//! Recall@10 / MRR@10 retention against exact f32 top-10 results.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use kivara_core::chunker::{AutoChunker, Chunker};
use kivara_core::pipeline::embed_missing;
use kivara_core::search::SearchFilter;
use kivara_core::storage::{Options, Storage};
use kivara_core::{DocKind, QuantizationMode as CoreQuant, ranking_quality};
use kivara_embed::{EmbeddingProvider, HashingEmbedder};

const VOCAB: &[&str] = &[
    "retrieval",
    "embedding",
    "index",
    "storage",
    "chunk",
    "vector",
    "query",
    "hybrid",
    "graph",
    "entity",
    "lexical",
    "cosine",
    "sqlite",
    "durability",
    "dedup",
    "hnsw",
    "rerank",
    "latency",
    "throughput",
    "fusion",
    "token",
    "payload",
    "marker",
    "signal",
    "batch",
    "digest",
    "ledger",
    "kernel",
    "hierarchy",
    "section",
];

/// Depth used for quantization recall and MRR reports.
const RECALL_K: usize = kivara_core::DEFAULT_RECALL_K;

/// One measured quantization row.
#[derive(Debug, Clone, Copy)]
struct RecallRow {
    name: &'static str,
    recall: f64,
    mrr: f64,
    p50: Duration,
    p99: Duration,
    bytes_per_vector: f64,
    saving_pct: f64,
}

/// Runs the benchmark suite and prints latency/throughput tables.
///
/// `scale_mode` is enabled by `--scale N`: for corpora above 10k chunks it
/// caps the query count and skips the dense/HNSW lanes so a 100k-chunk run
/// completes in bounded time while still measuring real ingestion and BM25.
/// `quantize` adds the measured recall/compression comparison; passing the
/// `--quantize` flag alone selects int8 for backward compatibility.
pub(crate) fn run(
    chunks: usize,
    queries: usize,
    seed: u64,
    quantize: Option<crate::QuantizeMode>,
    scale_mode: bool,
) -> Result<()> {
    let chunks = chunks.max(6);
    let queries = if scale_mode {
        queries.clamp(1, 32)
    } else {
        queries.max(10)
    };
    let docs = chunks.div_ceil(6);
    let encoding = match quantize {
        None => CoreQuant::F32,
        Some(crate::QuantizeMode::Int8) => CoreQuant::Int8,
        Some(crate::QuantizeMode::Binary) => CoreQuant::Binary1Bit,
    };
    println!(
        "kivara bench: {docs} documents (~{chunks} chunks), {queries} queries per lane, seed {seed}{}",
        if scale_mode { " [scale mode]" } else { "" }
    );
    if quantize.is_some() {
        println!(
            "quantization: {} Recall@10 / MRR@10 report enabled",
            encoding.as_str()
        );
    }

    let corpus: Vec<(String, String)> = (0..docs)
        .map(|index| (format!("bench/doc-{index}.md"), synthetic_doc(index, seed)))
        .collect();

    let storage = Storage::open_in_memory_with_options(Options {
        quantize_int8: encoding == CoreQuant::Int8,
        max_hnsw_memory_bytes: None,
    })?;
    let embedder: Arc<dyn EmbeddingProvider> =
        Arc::new(HashingEmbedder::new(HashingEmbedder::DEFAULT_DIM)?);
    let adapter = crate::PipelineEmbedder(Arc::clone(&embedder));
    println!("embedder: hashing (deterministic, offline)");

    // --- ingestion (chunk + transactional insert + FTS + entities) ---
    let chunker = AutoChunker::new(kivara_core::ChunkerConfig::default());
    let started = Instant::now();
    for (path, text) in &corpus {
        let doc_chunks = chunker.chunk(text)?;
        storage.add_document(path, DocKind::Markdown, text, &doc_chunks)?;
    }
    let ingest = started.elapsed();
    let stats = storage.stats()?;
    let total_bytes: usize = corpus.iter().map(|(_, text)| text.len()).sum();
    println!(
        "ingestion   {:>6} chunks in {:>9.1?} → {:>7.0} chunks/s · {:>6.1} MB/s",
        stats.chunks,
        ingest.as_secs_f64(),
        stats.chunks as f64 / ingest.as_secs_f64(),
        total_bytes as f64 / 1024.0 / 1024.0 / ingest.as_secs_f64(),
    );

    // --- 100k scale mode: bounded run, dense lanes intentionally skipped ---
    if scale_mode && stats.chunks > 10_000 {
        println!(
            "\nscale mode: {} chunks ingested; dense/vector/HNSW lanes skipped for a bounded run",
            stats.chunks
        );
        if quantize.is_some() {
            println!("recall report skipped in scale mode; run without --scale to measure it");
        }
        let bounded_queries = queries.max(1);
        let mut samples = Vec::with_capacity(bounded_queries);
        for index in 0..bounded_queries {
            let query = query_at(index, docs);
            let started = Instant::now();
            let hits = storage.search_lexical(&query, 8, None)?;
            samples.push(started.elapsed());
            if index == 0 && hits.is_empty() {
                anyhow::bail!("scale sanity check failed: lexical lane returned nothing");
            }
        }
        print_lane("lexical (scale)", &mut samples);
        println!(
            "scale complete: {} chunks, {} lexical queries",
            stats.chunks, bounded_queries
        );
        return Ok(());
    }

    // --- embedding + HNSW build ---
    let started = Instant::now();
    embed_missing(&storage, &adapter, 64)?;
    if encoding == CoreQuant::Binary1Bit {
        let converted = storage.compact_embeddings_to_binary(embedder.model_name())?;
        println!("compacted      {converted} vectors to 1-bit sign encoding");
    }
    let embed = started.elapsed();
    let started = Instant::now();
    let nodes = storage.persist_vector_index(embedder.model_name())?;
    let build = started.elapsed();
    println!(
        "embedding   {:>6} vectors in {:>9.1?} → {:>7.0} vectors/s",
        stats.chunks,
        embed.as_secs_f64(),
        stats.chunks as f64 / embed.as_secs_f64(),
    );
    println!(
        "hnsw build  {nodes:>6} nodes in {:>9.1?}",
        build.as_secs_f64()
    );
    let blob_bytes = storage.embedding_blob_bytes()?;
    let vector_count = storage.stats()?.embeddings;
    let per_vector = if vector_count > 0 {
        blob_bytes as f64 / vector_count as f64
    } else {
        0.0
    };
    println!(
        "vector blob {} bytes total → {:.0} bytes/vector ({})",
        blob_bytes,
        per_vector,
        encoding.as_str(),
    );

    // --- retrieval lanes ---
    let queries_vec: Vec<String> = (0..queries).map(|index| query_at(index, docs)).collect();
    let filter = SearchFilter {
        document_path: None,
        collection: None,
        metadata: None,
        embedding_model: Some(embedder.model_name().to_string()),
        metric: None,
    };
    let query_vectors =
        embedder.embed(&queries_vec.iter().map(String::as_str).collect::<Vec<_>>())?;

    let mut lexical_samples = Vec::with_capacity(queries);
    let mut vector_samples = Vec::with_capacity(queries);
    let mut hybrid_samples = Vec::with_capacity(queries);
    let mut graph_samples = Vec::with_capacity(queries);
    for (index, query) in queries_vec.iter().enumerate() {
        let vector = &query_vectors[index];

        let started = Instant::now();
        let lexical = storage.search_lexical(query, 8, None)?;
        lexical_samples.push(started.elapsed());

        let started = Instant::now();
        let vector_hits = storage.search_vector(vector, 8, Some(&filter))?;
        vector_samples.push(started.elapsed());

        let started = Instant::now();
        let hybrid =
            storage.search_hybrid_with_boost(query, Some(vector), 8, Some(&filter), false)?;
        hybrid_samples.push(started.elapsed());

        let started = Instant::now();
        let graph =
            storage.search_hybrid_with_boost(query, Some(vector), 8, Some(&filter), true)?;
        graph_samples.push(started.elapsed());

        // Sanity: lanes must actually retrieve.
        if index == 0
            && lexical.is_empty()
            && vector_hits.is_empty()
            && hybrid.is_empty()
            && graph.is_empty()
        {
            anyhow::bail!("benchmark sanity check failed: all lanes returned nothing");
        }
    }

    println!(
        "\n{:<14} {:>12} {:>12} {:>12} {:>10}",
        "lane", "p50", "p95", "p99", "qps"
    );
    print_lane("lexical", &mut lexical_samples);
    print_lane("vector (HNSW)", &mut vector_samples);
    print_lane("hybrid", &mut hybrid_samples);
    print_lane("hybrid+graph", &mut graph_samples);

    if quantize.is_some() {
        let rows = measure_quantization_recall(&corpus, queries)?;
        print_recall(&rows);
    }
    Ok(())
}

/// Measures Recall@10, MRR@10, p50/p99 and byte savings for f32, int8 and
/// binary 1-bit storage. Ground truth is the exact f32 brute-force top-10;
/// approximate lanes use the same brute-force path so HNSW approximation does
/// not contaminate the quantization measurement.
fn measure_quantization_recall(
    corpus: &[(String, String)],
    queries: usize,
) -> Result<Vec<RecallRow>> {
    let f32_store = prepare_recall_store(corpus, CoreQuant::F32)?;
    let int8_store = prepare_recall_store(corpus, CoreQuant::Int8)?;
    let bin_store = prepare_recall_store(corpus, CoreQuant::Binary1Bit)?;
    let embedder = HashingEmbedder::new(HashingEmbedder::DEFAULT_DIM)?;
    let docs = corpus.len().max(1);
    let queries_vec: Vec<String> = (0..queries.max(1)).map(|i| query_at(i, docs)).collect();
    let query_vectors =
        embedder.embed(&queries_vec.iter().map(String::as_str).collect::<Vec<_>>())?;

    let mut sum: [(f64, f64); 3] = [(0.0, 0.0); 3];
    let mut samples: [Vec<Duration>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let stores = [&f32_store, &int8_store, &bin_store];

    for (index, vector) in query_vectors.iter().enumerate() {
        for (lane, storage) in stores.iter().enumerate() {
            let started = Instant::now();
            let hits = if lane == 2 {
                storage.search_binary(vector, RECALL_K, None)?
            } else {
                storage.search_vector(vector, RECALL_K, None)?
            };
            samples[lane].push(started.elapsed());
            let ids: Vec<i64> = hits.iter().map(|hit| hit.chunk_id).collect();
            if lane == 0 {
                // f32 is the ground-truth lane.
                sum[0].0 += 1.0;
                sum[0].1 += 1.0;
            } else {
                let truth: Vec<i64> = stores[0]
                    .search_vector(vector, RECALL_K, None)?
                    .iter()
                    .map(|hit| hit.chunk_id)
                    .collect();
                let quality = ranking_quality(&truth, &ids, RECALL_K)?;
                sum[lane].0 += quality.recall_at_k;
                sum[lane].1 += quality.mrr_at_k;
            }
            if index == 0 && hits.is_empty() {
                anyhow::bail!("recall benchmark sanity check: vector lane returned nothing");
            }
        }
    }

    let query_count = query_vectors.len() as f64;
    let f32_bytes = byte_baseline(&f32_store)?;
    let rows = [
        (0usize, "f32", &f32_store),
        (1usize, "int8", &int8_store),
        (2usize, "binary 1-bit", &bin_store),
    ]
    .into_iter()
    .map(|(lane, name, storage)| {
        let bytes = bytes_per_vector(storage)?;
        let mut timing = std::mem::take(&mut samples[lane]);
        Ok(RecallRow {
            name,
            recall: sum[lane].0 / query_count,
            mrr: sum[lane].1 / query_count,
            p50: percentile(&mut timing, 50),
            p99: percentile(&mut timing, 99),
            saving_pct: if f32_bytes > 0.0 {
                (1.0 - bytes / f32_bytes) * 100.0
            } else {
                0.0
            },
            bytes_per_vector: bytes,
        })
    })
    .collect::<Result<Vec<_>>>()?;
    Ok(rows)
}

fn prepare_recall_store(corpus: &[(String, String)], encoding: CoreQuant) -> Result<Storage> {
    let storage = Storage::open_in_memory_with_options(Options {
        quantize_int8: encoding == CoreQuant::Int8,
        max_hnsw_memory_bytes: None,
    })?;
    let embedder: Arc<dyn EmbeddingProvider> =
        Arc::new(HashingEmbedder::new(HashingEmbedder::DEFAULT_DIM)?);
    let adapter = crate::PipelineEmbedder(Arc::clone(&embedder));
    let chunker = AutoChunker::new(kivara_core::ChunkerConfig::default());
    for (path, text) in corpus {
        let chunks = chunker.chunk(text)?;
        storage.add_document(path, DocKind::Markdown, text, &chunks)?;
    }
    embed_missing(&storage, &adapter, 64)?;
    if encoding == CoreQuant::Binary1Bit {
        storage.compact_embeddings_to_binary(embedder.model_name())?;
    }
    Ok(storage)
}

fn byte_baseline(storage: &Storage) -> Result<f64> {
    bytes_per_vector(storage)
}

fn bytes_per_vector(storage: &Storage) -> Result<f64> {
    let count = storage.stats()?.embeddings.max(1) as f64;
    Ok(storage.embedding_blob_bytes()? as f64 / count)
}

fn print_recall(rows: &[RecallRow]) {
    println!(
        "\n{:<14} {:>10} {:>9} {:>10} {:>10} {:>13} {:>10}",
        "encoding", "recall@10", "mrr@10", "p50", "p99", "bytes/vector", "saving"
    );
    for row in rows {
        println!(
            "{:<14} {:>10.4} {:>9.4} {:>10} {:>10} {:>13.0} {:>9.1}%",
            row.name,
            row.recall,
            row.mrr,
            fmt_duration(row.p50),
            fmt_duration(row.p99),
            row.bytes_per_vector,
            row.saving_pct,
        );
    }
    println!("ground truth: exact f32 brute-force top-10; same scan path for every encoding");
    println!("binary recall uses Hamming; HNSW lanes above use decoded sign vectors");
}

fn print_lane(name: &str, samples: &mut [Duration]) {
    samples.sort();
    let p50 = percentile(samples, 50);
    let p95 = percentile(samples, 95);
    let p99 = percentile(samples, 99);
    let mean = samples.iter().sum::<Duration>().as_secs_f64() / samples.len() as f64;
    println!(
        "{name:<14} {:>12} {:>12} {:>12} {:>9.0}/s",
        fmt_duration(p50),
        fmt_duration(p95),
        fmt_duration(p99),
        1.0 / mean,
    );
}

fn percentile(sorted: &mut [Duration], p: usize) -> Duration {
    sorted.sort();
    let index = sorted.len().saturating_sub(1) * p / 100;
    sorted[index]
}

fn fmt_duration(duration: Duration) -> String {
    let micros = duration.as_nanos() as f64 / 1_000.0;
    if micros < 1_000.0 {
        format!("{micros:.0} µs")
    } else if micros < 1_000_000.0 {
        format!("{:.2} ms", micros / 1_000.0)
    } else {
        format!("{:.2} s", micros / 1_000_000.0)
    }
}

fn query_at(index: usize, docs: usize) -> String {
    format!(
        "{} {} marker{}",
        VOCAB[(index * 7) % VOCAB.len()],
        VOCAB[(index * 13 + 5) % VOCAB.len()],
        index % docs
    )
}

/// Deterministic Markdown document with five padded sections (~6 chunks).
fn synthetic_doc(index: usize, seed: u64) -> String {
    let mut state = (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    let mut text = format!("# Bench Document {index}\n\n");
    for section in 0..5 {
        text.push_str(&format!("## Section {index}-{section}\n\n"));
        let mut paragraph = String::new();
        for _ in 0..45 {
            paragraph.push_str(VOCAB[(next() as usize) % VOCAB.len()]);
            paragraph.push(' ');
        }
        paragraph.push_str(&format!("marker{index}x{section}."));
        text.push_str(&paragraph);
        text.push_str("\n\n");
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_recall_report_measures_all_three_encodings() {
        let corpus: Vec<(String, String)> = (0..10)
            .map(|index| (format!("bench/doc-{index}.md"), synthetic_doc(index, 7)))
            .collect();
        let rows = measure_quantization_recall(&corpus, 12).expect("recall report");
        assert_eq!(rows.len(), 3);
        assert!((rows[0].recall - 1.0).abs() < 1e-9, "f32 is ground truth");
        assert!(
            (rows[0].mrr - 1.0).abs() < 1e-9,
            "f32 is first-choice truth"
        );
        assert!(rows[1].recall >= 0.5, "int8 must retain most of the top-10");
        assert!(rows[1].bytes_per_vector < rows[0].bytes_per_vector);
        assert!(rows[2].bytes_per_vector < rows[1].bytes_per_vector);
        assert!(rows[2].saving_pct > 90.0, "binary 1-bit saves >90% bytes");
        for row in &rows {
            assert!(row.recall >= 0.0 && row.recall <= 1.0);
            assert!(row.mrr >= 0.0 && row.mrr <= 1.0);
        }
    }
}
