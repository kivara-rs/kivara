//! `kivara bench`: structured performance benchmarks over a deterministic
//! synthetic corpus — ingestion throughput, embedding, HNSW build, and
//! p50/p95/p99 latency for every retrieval lane.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use kivara_core::chunker::{AutoChunker, Chunker};
use kivara_core::pipeline::embed_missing;
use kivara_core::search::SearchFilter;
use kivara_core::storage::Storage;
use kivara_embed::HashingEmbedder;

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

/// Runs the benchmark suite and prints a latency/throughput table.
///
/// `scale_mode` is enabled by `--scale N`: for corpora above 10k chunks it
/// caps the query count and skips the dense/HNSW lanes so a 100k-chunk run
/// completes in bounded time while still measuring real ingestion and BM25.
pub(crate) fn run(
    chunks: usize,
    queries: usize,
    seed: u64,
    quantize_int8: bool,
    scale_mode: bool,
) -> Result<()> {
    let chunks = chunks.max(6);
    let queries = if scale_mode {
        queries.clamp(1, 32)
    } else {
        queries.max(10)
    };
    let docs = chunks.div_ceil(6);
    println!(
        "kivara bench: {docs} documents (~{chunks} chunks), {queries} queries per lane, seed {seed}{}",
        if scale_mode { " [scale mode]" } else { "" }
    );
    if quantize_int8 {
        println!("quantization: int8 (affine per-vector)");
    }

    let storage = Storage::open_in_memory_with_options(kivara_core::storage::Options {
        quantize_int8,
        max_hnsw_memory_bytes: None,
    })?;
    let embedder: Arc<dyn kivara_embed::EmbeddingProvider> =
        Arc::new(HashingEmbedder::new(HashingEmbedder::DEFAULT_DIM)?);
    let adapter = crate::PipelineEmbedder(Arc::clone(&embedder));
    println!("embedder: hashing (deterministic, offline)");

    let corpus: Vec<(String, String)> = (0..docs)
        .map(|index| (format!("bench/doc-{index}.md"), synthetic_doc(index, seed)))
        .collect();

    // --- ingestion (chunk + transactional insert + FTS + entities) ---
    let chunker = AutoChunker::new(kivara_core::ChunkerConfig::default());
    let started = Instant::now();
    for (path, text) in &corpus {
        let doc_chunks = chunker.chunk(text)?;
        storage.add_document(path, kivara_core::DocKind::Markdown, text, &doc_chunks)?;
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
        let bounded_queries = queries.max(1);
        let mut samples = Vec::with_capacity(bounded_queries);
        for index in 0..bounded_queries {
            let query = format!(
                "{} {} marker{}",
                VOCAB[(index * 7) % VOCAB.len()],
                VOCAB[(index * 13 + 5) % VOCAB.len()],
                index % docs
            );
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
        if quantize_int8 { "int8" } else { "f32" },
    );

    // --- retrieval lanes ---
    let queries_vec: Vec<String> = (0..queries)
        .map(|index| {
            format!(
                "{} {} marker{}",
                VOCAB[(index * 7) % VOCAB.len()],
                VOCAB[(index * 13 + 5) % VOCAB.len()],
                index % docs
            )
        })
        .collect();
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
    Ok(())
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

fn percentile(sorted: &[Duration], p: usize) -> Duration {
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
