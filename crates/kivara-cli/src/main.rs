#![forbid(unsafe_code)]
//! `kivara` — command line front end for the Kivara embedded RAG engine.
//!
//! Surfaces: [`init`](Command::Init), [`add`](Command::Add),
//! [`query`](Command::Query), [`ask`](Command::Ask), [`chat`](Command::Chat)
//! (interactive REPL), [`serve`](Command::Serve) (token-authenticated REST
//! API), [`ui`](Command::Ui) (visual Studio), [`mcp`](Command::Mcp),
//! [`watch`](Command::Watch), [`bench`](Command::Bench) and
//! [`stats`](Command::Stats), plus the security, governance, federation,
//! quantization, snapshot, media, multilingual, import and mesh tool families.

mod ask;
mod bench;
mod bundle_cmd;
mod chat;
mod governance_cmd;
mod mcp;
mod media_cmd;
mod serve;
mod ui_server;
mod vault_cmd;
mod watch;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::{CommandFactory, Parser, Subcommand};
use kivara_core::pipeline::{self, BatchEmbedder};
use kivara_core::search::SearchFilter;
use kivara_core::storage::{Stats, Storage};
use kivara_embed::{EmbeddingProvider, HashingEmbedder};

/// Fallback embedding dimension when the hashing embedder is used.
const EMBED_DIM: usize = HashingEmbedder::DEFAULT_DIM;

#[derive(Debug, Parser)]
#[command(
    name = "kivara",
    version,
    about = "Kivara — single-file embedded RAG engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
    /// Password for sealed `.kiv` bundles (`KIVARA_PASSWORD` is also read).
    #[arg(long, global = true)]
    password: Option<String>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Create a new (or open an existing) .kiv index file.
    Init {
        /// Path to the .kiv file.
        #[arg(default_value = "index.kiv")]
        path: PathBuf,
        /// Store newly written embeddings as affine int8 blobs (~75% smaller).
        #[arg(long)]
        quantize: Option<QuantizeMode>,
        /// Run the guided terminal setup wizard.
        #[arg(long)]
        interactive: bool,
    },
    /// Ingest files and directories (chunk, embed, link entities).
    Add {
        /// Path to the .kiv file.
        path: PathBuf,
        /// Files or directories to ingest.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Recurse into subdirectories for directory inputs.
        #[arg(long)]
        recursive: bool,
        /// Store newly written embeddings as affine int8 blobs (~75% smaller).
        #[arg(long)]
        quantize: Option<QuantizeMode>,
        /// Logical collection to ingest into (default: "default").
        #[arg(long)]
        collection: Option<String>,
        /// Embedding backend: `onnx` (default), `remote` (OpenAI-compatible
        /// HTTP endpoint) or `hashing` (offline).
        #[arg(long, visible_alias = "provider")]
        embedder: Option<String>,
    },
    /// Synthesize an answer to a question from the index via any
    /// OpenAI-compatible chat endpoint (Ollama by default).
    Ask {
        /// The question to answer.
        question: String,
        /// Path to the .kiv file.
        #[arg(long)]
        db: PathBuf,
        /// OpenAI-compatible base URL (chat completions).
        #[arg(long, default_value = "http://localhost:11434/v1")]
        endpoint: String,
        /// Model name understood by the endpoint.
        #[arg(long, default_value = "llama3.2")]
        model: String,
        /// Number of context chunks to retrieve.
        #[arg(long, default_value_t = 6)]
        top_k: usize,
        /// Embedding backend: `onnx` (default), `remote` (OpenAI-compatible
        /// HTTP endpoint) or `hashing` (offline).
        #[arg(long, visible_alias = "provider")]
        embedder: Option<String>,
    },
    /// Serve the Model Context Protocol (MCP) server over stdio, exposing the
    /// .kiv file as persistent long-term memory for AI agents.
    Mcp {
        /// Path to the .kiv file.
        path: PathBuf,
    },
    /// Run a hybrid (BM25 + HNSW vector, RRF-fused, graph-boosted) query with
    /// optional cross-encoder reranking.
    Query {
        /// Path to the .kiv file.
        path: PathBuf,
        /// The query text.
        query: String,
        /// Maximum number of results.
        #[arg(long, default_value_t = 8)]
        top_k: usize,
        /// Disable the vector half (BM25 only).
        #[arg(long)]
        no_vector: bool,
        /// Disable cross-encoder reranking of the top candidates.
        #[arg(long)]
        no_rerank: bool,
        /// Disable knowledge-graph boosting of entity-related chunks.
        #[arg(long)]
        no_graph_boost: bool,
        /// Restrict results to one logical collection.
        #[arg(long)]
        collection: Option<String>,
        /// Enable MMR diversity reranking after fusion (0.0 = max diversity,
        /// 1.0 = max relevance). Omit to keep pure relevance order.
        #[arg(long)]
        mmr_lambda: Option<f32>,
        /// Query additional bundles without merging their data (repeatable).
        #[arg(long = "link")]
        links: Vec<PathBuf>,
        /// Read-only query against a named snapshot.
        #[arg(long)]
        as_of: Option<String>,
        /// Energy budget: battery | balanced | performance.
        #[arg(long)]
        power_mode: Option<String>,
        /// Named retrieval recipe to load from the bundle.
        #[arg(long)]
        recipe: Option<String>,
        /// Agent identity used for traveling-policy checks.
        #[arg(long, default_value = "cli")]
        agent: String,
    },
    /// Delete a document (and all derived artifacts) from the index.
    Delete {
        /// Document path as ingested (display string).
        path: String,
        /// Path to the .kiv file.
        #[arg(long)]
        db: PathBuf,
        /// Restrict deletion to one collection (default: every collection
        /// sharing the path).
        #[arg(long)]
        collection: Option<String>,
    },
    /// List the logical collections present in a .kiv file.
    Collections {
        /// Path to the .kiv file.
        path: PathBuf,
    },
    /// Diagnose the health of a .kiv file and optionally self-heal it:
    /// SQLite integrity, FTS5 consistency, KVHX graph validity, orphaned
    /// knowledge-graph rows, WAL compaction.
    Doctor {
        /// Path to the .kiv file.
        path: PathBuf,
        /// Apply repairs (FTS5 rebuild, KVHX blob deletion, orphan pruning,
        /// WAL checkpoint + VACUUM) after diagnosis.
        #[arg(long)]
        repair: bool,
    },
    /// Serve a token-authenticated JSON REST API over one .kiv bundle for
    /// Flutter, mobile, Go, Java and browser clients.
    Serve {
        /// Path to the .kiv file.
        path: PathBuf,
        /// TCP port for the REST API.
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Bind address (127.0.0.1 by default; 0.0.0.0 exposes it on the LAN).
        #[arg(long, default_value = "127.0.0.1")]
        bind: String,
        /// Bearer token (defaults to KIVARA_SERVE_TOKEN or a generated token).
        #[arg(long)]
        token: Option<String>,
    },
    /// Start an interactive terminal chat session with conversational history
    /// and exact [doc > section | page/line] citations.
    Chat {
        /// Path to the .kiv file.
        path: PathBuf,
        /// Number of context chunks to retrieve per turn.
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        /// Embedding backend (onnx | remote | hashing).
        #[arg(long, visible_alias = "provider")]
        embedder: Option<String>,
    },
    /// Serve the visual Kivara Studio UI on http://127.0.0.1:7878.
    Ui {
        /// Path to the .kiv file.
        path: PathBuf,
        /// TCP port for the local Studio server.
        #[arg(long, default_value_t = 7878)]
        port: u16,
        /// Open the Studio URL in the default browser.
        #[arg(long)]
        open: bool,
    },
    /// Watch a directory and incrementally index changes into a .kiv file.
    Watch {
        /// Directory to monitor.
        dir: PathBuf,
        /// Path to the .kiv file (created when missing).
        #[arg(long)]
        db: PathBuf,
        /// Quiet period (ms) before a burst of changes is indexed.
        #[arg(long, default_value_t = 1500)]
        debounce_ms: u64,
    },
    /// Run structured performance benchmarks over a synthetic corpus.
    Bench {
        /// Approximate number of chunks to ingest.
        #[arg(long, default_value_t = 1500)]
        chunks: usize,
        /// Timed queries per retrieval lane.
        #[arg(long, default_value_t = 200)]
        queries: usize,
        /// Seed for the deterministic synthetic corpus.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Embedding encoding to benchmark: omit for plain f32, pass the flag
        /// alone for int8, or pass `--quantize binary` for 1-bit storage.
        ///
        /// Adds a Recall@10 / MRR@10 / p50 / p99 comparison against exact
        /// f32 top-10 results.
        #[arg(long, num_args = 0..=1, default_missing_value = "int8")]
        quantize: Option<QuantizeMode>,
        /// Scale mode: ingest this many chunks (e.g. 100000) with a bounded
        /// query set. Dense lanes are skipped for corpora above 10k chunks.
        #[arg(long)]
        scale: Option<usize>,
    },
    /// Show index statistics.
    Stats {
        /// Path to the .kiv file.
        path: PathBuf,
        /// Restrict statistics to one collection.
        #[arg(long)]
        collection: Option<String>,
    },
    /// Migrate a legacy `.kivra` bundle to `.kiv` (source kept as backup).
    Migrate {
        /// Path to the legacy (or current) bundle.
        path: PathBuf,
    },
    /// Create a named snapshot of the current bundle state.
    Snapshot {
        /// Path to the .kiv file.
        #[arg(long)]
        db: PathBuf,
        /// Unique snapshot name.
        name: String,
        /// Optional human note.
        #[arg(long, default_value = "")]
        note: String,
    },
    /// List named snapshots stored inside the bundle.
    Snapshots {
        /// Path to the .kiv file.
        path: PathBuf,
    },
    /// Diff two named snapshots, a snapshot against the current state, or two
    /// bundle files (`--other`).
    Diff {
        /// Path to the .kiv file.
        path: PathBuf,
        /// Left snapshot name.
        from: String,
        /// Right snapshot name (omit to compare against the current state).
        to: Option<String>,
        /// Compare against a second bundle file instead of snapshots.
        #[arg(long)]
        other: Option<PathBuf>,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Restore the bundle to a named snapshot.
    Rollback {
        /// Path to the .kiv file.
        #[arg(long)]
        db: PathBuf,
        /// Snapshot name to restore.
        name: String,
    },
    /// Get or set the distance metric for a collection.
    Metric {
        /// Path to the .kiv file.
        path: PathBuf,
        /// Collection name.
        #[arg(long, default_value = "default")]
        collection: String,
        /// Set the metric: cosine, dot or euclidean (omit to read).
        #[arg(long)]
        set: Option<String>,
    },
    /// Add a self-evaluation case `(query, expected id, language)`.
    EvalAdd {
        /// Path to the .kiv file.
        #[arg(long)]
        db: PathBuf,
        /// Query text.
        query: String,
        /// Expected document path or `chunk:<id>`.
        #[arg(long)]
        expected: String,
        /// Language tag for per-language metrics.
        #[arg(long, default_value = "en")]
        language: String,
        /// Optional note.
        #[arg(long, default_value = "")]
        note: String,
    },
    /// List stored self-evaluation cases.
    EvalList {
        /// Path to the .kiv file.
        path: PathBuf,
    },
    /// Remove a self-evaluation case by id.
    EvalRemove {
        /// Path to the .kiv file.
        #[arg(long)]
        db: PathBuf,
        /// Case id.
        id: i64,
    },
    /// Run stored eval cases and report Hit@K, MRR and latency regressions.
    Eval {
        /// Path to the .kiv file.
        path: PathBuf,
        /// Cutoff for Hit@K.
        #[arg(long, default_value_t = 5)]
        k: usize,
        /// Optional baseline report JSON for regression detection.
        #[arg(long)]
        baseline: Option<PathBuf>,
        /// Lexical-only evaluation (no embedder, fully offline).
        #[arg(long)]
        no_vector: bool,
    },
    /// Export a self-contained, public-only static HTML search preview.
    ExportHtml {
        /// Path to the .kiv file.
        path: PathBuf,
        /// Output HTML file.
        #[arg(short, long, default_value = "preview.html")]
        output: PathBuf,
    },
    /// Record a good/bad relevance annotation for a query result.
    Annotate {
        /// Path to the .kiv file.
        #[arg(long)]
        db: PathBuf,
        /// Query that produced the result.
        query: String,
        /// Verdict: good or bad.
        #[arg(long)]
        verdict: String,
        /// Document path of the annotated result.
        #[arg(long, default_value = "")]
        document: String,
        /// Chunk id of the annotated result.
        #[arg(long)]
        chunk_id: Option<i64>,
        /// Optional note.
        #[arg(long, default_value = "")]
        note: String,
    },
    /// List relevance annotations.
    Annotations {
        /// Path to the .kiv file.
        path: PathBuf,
        /// Restrict to one query.
        #[arg(long)]
        query: Option<String>,
    },
    /// Show the local retrieval observability snapshot (zero external telemetry).
    Observability {
        /// Path to the .kiv file.
        path: PathBuf,
    },
    /// Estimate token count and remote-embedding API cost before ingestion.
    Cost {
        /// Files or directories to estimate.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Recurse into directories.
        #[arg(long)]
        recursive: bool,
        /// Embedding model id (drives the default price).
        #[arg(long, default_value = "text-embedding-3-small")]
        model: String,
        /// Select the provider and use its default model/price matrix.
        #[arg(long, visible_alias = "embedder")]
        provider: Option<String>,
        /// USD per million tokens (0 = model default).
        #[arg(long, default_value_t = 0.0)]
        price: f64,
        /// Inputs per request.
        #[arg(long, default_value_t = 32)]
        batch_size: usize,
    },
    /// Show the number of content-addressed cached embeddings in a bundle.
    CacheStats {
        /// Path to the .kiv file.
        path: PathBuf,
    },
    /// Print brand and file-extension compatibility information.
    Brand,
    /// Store a compressed media blob with header probes and a caption index.
    ///
    /// No pixels, frames or audio samples are decoded; no neural vision or
    /// speech model is used. Thumbnails are deterministic hash patterns.
    MediaAdd {
        /// Path to the .kiv bundle.
        #[arg(long, default_value = "index.kiv")]
        db: PathBuf,
        /// Media file to ingest (.png/.jpg/.webp/.wav/.mp3/.ogg/.mp4/.mkv).
        path: PathBuf,
        /// Caption/transcript: drives text-to-media retrieval in v0.1.x.
        ///
        /// Empty captions leave only a 16-byte content fingerprint and a
        /// modality marker, so an uncaptioned image cannot match a text query.
        #[arg(long, default_value = "")]
        caption: String,
        /// Logical collection.
        #[arg(long, default_value = "default")]
        collection: String,
        /// Mark the asset private (excluded from public HTML exports).
        #[arg(long)]
        private: bool,
    },
    /// List stored media metadata (paths, probes, sizes, visibility).
    MediaList {
        /// Path to the .kiv bundle.
        path: PathBuf,
        /// Restrict to one media family (image/audio/video).
        #[arg(long)]
        media_type: Option<String>,
        /// Restrict to one collection.
        #[arg(long)]
        collection: Option<String>,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Search media captions and hashing shared-space vectors (text → media).
    ///
    /// Retrieval matches caption tokens plus a content fingerprint. There is
    /// no visual/audio understanding; results are always public assets.
    MediaSearch {
        /// Path to the .kiv bundle.
        path: PathBuf,
        /// Natural-language query matched against stored captions/vectors.
        query: String,
        /// Number of results.
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        /// Restrict to one media family (image/audio/video).
        #[arg(long)]
        media_type: Option<String>,
        /// Use caption token overlap only; skip the vector lane.
        #[arg(long)]
        caption_only: bool,
    },
    /// Inspect stored media metadata, approximate segments and thumbnail bytes.
    MediaInfo {
        /// Path to the .kiv bundle.
        path: PathBuf,
        /// Media asset id.
        id: i64,
    },
    /// Detect the script/language of a text and show the routed recipe.
    LangDetect {
        /// Text to analyze.
        text: String,
    },
    /// Import, export or list portable `.kiv-tune.json` language packages.
    LangPack {
        /// Path to the .kiv bundle.
        #[arg(long, default_value = "index.kiv")]
        db: PathBuf,
        /// Language code for export (default `am`).
        #[arg(long, default_value = "am")]
        language: String,
        /// Write a tuning package to this file.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Import a tuning package from this file.
        #[arg(long)]
        input: Option<PathBuf>,
        /// Export the built-in Amharic starter pack.
        #[arg(long)]
        builtin: bool,
    },
    /// Show language sandbox and multilingual retrieval statistics for a bundle.
    LangStats {
        /// Path to the .kiv bundle.
        path: PathBuf,
    },
    /// Inspect a low-scoring match and optionally annotate it.
    LangInspect {
        /// Path to the .kiv bundle.
        path: PathBuf,
        /// Query to inspect.
        query: String,
        /// Expected document/chunk id.
        #[arg(long)]
        expected: String,
        /// Cutoff K.
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        /// Store a good/bad annotation for this case.
        #[arg(long)]
        annotate: bool,
    },
    /// Grid-search BM25/vector/graph weights from stored eval cases.
    LangTune {
        /// Path to the .kiv bundle.
        #[arg(long, default_value = "index.kiv")]
        db: PathBuf,
        /// Language code to tune.
        #[arg(long, default_value = "am")]
        language: String,
        /// Cutoff K used while tuning.
        #[arg(long, default_value_t = 5)]
        k: usize,
    },
    /// Remember one agent episode.
    Remember {
        /// Path to the .kiv bundle.
        #[arg(long, default_value = "index.kiv")]
        db: PathBuf,
        /// Episode/session id.
        #[arg(long, default_value = "default")]
        episode: String,
        /// Episode content.
        content: String,
        /// Static importance (0..=1).
        #[arg(long, default_value_t = 0.7)]
        importance: f64,
        /// Trust multiplier (0..=1).
        #[arg(long, default_value_t = 0.5)]
        trust: f64,
        /// Exponential decay rate per day.
        #[arg(long, default_value_t = 0.01)]
        decay: f64,
    },
    /// Recall episodes with time-decayed scoring.
    Recall {
        /// Path to the .kiv bundle.
        path: PathBuf,
        /// Query text.
        query: String,
        /// Number of episodes.
        #[arg(long, default_value_t = 5)]
        limit: usize,
    },
    /// Adaptive index pruning: dry-run preview, then approved execution.
    Prune {
        /// Path to the .kiv bundle.
        #[arg(long, default_value = "index.kiv")]
        db: PathBuf,
        /// Approval token from a previous dry-run preview.
        #[arg(long)]
        confirm: Option<String>,
        /// Maximum candidates in the preview.
        #[arg(long, default_value_t = 1000)]
        max_candidates: usize,
    },
    /// Encrypt a bundle with Argon2id + ChaCha20-Poly1305.
    Seal {
        /// Plaintext .kiv bundle.
        path: PathBuf,
        /// Output container (default: <path>.sealed).
        #[arg(long)]
        output: Option<PathBuf>,
        /// Use fast test-only KDF parameters.
        #[arg(long)]
        fast: bool,
    },
    /// Authenticate and decrypt a sealed bundle.
    Unseal {
        /// Sealed container.
        path: PathBuf,
        /// Output plaintext bundle.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Scan stored chunks for prompt injection and assign trust levels.
    Sanitize {
        /// Path to the .kiv file.
        path: PathBuf,
    },
    /// Import JSONL, CSV or ChromaDB records into a .kiv bundle.
    Import {
        /// Destination .kiv bundle.
        #[arg(long, default_value = "index.kiv")]
        db: PathBuf,
        /// JSONL/CSV files or ChromaDB directories.
        #[arg(required = true)]
        sources: Vec<PathBuf>,
        /// Explicit format: jsonl, csv or chroma (auto-detected by default).
        #[arg(long)]
        format: Option<String>,
        /// Logical collection to write into.
        #[arg(long)]
        collection: Option<String>,
        /// CSV text column name (or 0-based index without a header).
        #[arg(long, default_value = "text")]
        text_column: String,
        /// Comma-separated CSV metadata columns.
        #[arg(long)]
        metadata_columns: Option<String>,
        /// Treat the first CSV row as a header (default: true).
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        has_header: bool,
        /// CSV field delimiter (comma or tab).
        #[arg(long, default_value = ",")]
        delimiter: String,
        /// Embedding provider (inherits --provider rules).
        #[arg(long, visible_alias = "provider")]
        embedder: Option<String>,
    },
    /// Generate an Ed25519 signing keypair for bundle attestation.
    Keygen {
        /// Output file for the private key (keep it secret).
        output: PathBuf,
    },
    /// Sign a bundle's canonical manifest with an Ed25519 key.
    Sign {
        /// Bundle to sign.
        path: PathBuf,
        /// Private key file created by `kivara keygen`.
        #[arg(long)]
        key: PathBuf,
    },
    /// Verify a bundle's Ed25519 attestation.
    Verify {
        /// Bundle to verify.
        path: PathBuf,
    },
    /// Inspect or replace the traveling bundle policy.
    Policy {
        /// Bundle to inspect/update.
        path: PathBuf,
        /// Print the current policy as JSON.
        #[arg(long, conflicts_with = "set")]
        show: bool,
        /// Replace the policy with a JSON object.
        #[arg(long)]
        set: Option<String>,
    },
    /// Manage versioned retrieval recipes stored in a bundle.
    Recipe {
        /// Bundle path.
        path: PathBuf,
        /// Save a recipe from inline JSON.
        #[arg(long, conflicts_with_all = ["list", "rollback"])]
        save: Option<String>,
        /// List all versions of a recipe.
        #[arg(long)]
        list: Option<String>,
        /// Roll a recipe back to an earlier version.
        #[arg(long)]
        rollback: Option<String>,
        /// Target version for --rollback.
        #[arg(long, default_value_t = 1)]
        version: u32,
        /// Recipe name for --save.
        #[arg(long, default_value = "default")]
        name: String,
    },
    /// Peer-to-peer LAN bundle exchange with Ed25519 verification.
    Mesh {
        /// Serve authenticated bundles on the LAN.
        #[command(subcommand)]
        action: MeshAction,
    },
}

/// Mesh subcommands.
#[derive(Debug, clap::Subcommand)]
enum MeshAction {
    /// Publish one bundle to LAN peers.
    Serve {
        /// Bundle to share.
        path: PathBuf,
        /// TCP port to listen on.
        #[arg(long, default_value_t = kivara_core::DEFAULT_MESH_PORT)]
        port: u16,
        /// Signing key file.
        #[arg(long)]
        key: PathBuf,
    },
    /// Fetch and verify a bundle from a LAN peer.
    Fetch {
        /// Peer address, e.g. 127.0.0.1:48765.
        peer: String,
        /// Bundle name advertised by the peer.
        name: String,
        /// Output path.
        #[arg(long)]
        output: PathBuf,
        /// Optional trusted public key (hex or key file contents).
        #[arg(long)]
        trusted_key: Option<PathBuf>,
    },
}

/// Embedding storage encodings selectable from the CLI.
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
enum QuantizeMode {
    /// Affine per-vector int8 quantization (~75% smaller blobs).
    Int8,
    /// One sign bit per dimension with Hamming scoring (~96.5% smaller).
    ///
    /// Recall depends on dense learned embeddings: on sparse hashing vectors
    /// `kivara bench --quantize binary` measures only ~0.4% Recall@10.
    Binary,
}

fn quantize_options(quantize: Option<QuantizeMode>) -> kivara_core::storage::Options {
    kivara_core::storage::Options {
        quantize_int8: matches!(quantize, Some(QuantizeMode::Int8)),
        max_hnsw_memory_bytes: None,
    }
}

/// Top-level help sections. Clap 4 renders all subcommands under one heading,
/// so root `--help` is assembled from the generated command metadata instead.
const HELP_GROUPS: &[(&str, &[&str])] = &[
    (
        "Core Commands",
        &[
            "init",
            "add",
            "ask",
            "query",
            "delete",
            "collections",
            "stats",
            "migrate",
            "metric",
            "help",
        ],
    ),
    (
        "Servers & Interactive",
        &["mcp", "serve", "chat", "ui", "watch"],
    ),
    (
        "Snapshots & Evaluation",
        &[
            "snapshot",
            "snapshots",
            "diff",
            "rollback",
            "eval-add",
            "eval-list",
            "eval-remove",
            "eval",
            "export-html",
            "annotate",
            "annotations",
            "observability",
        ],
    ),
    (
        "Security & Governance",
        &[
            "seal", "unseal", "sanitize", "keygen", "sign", "verify", "policy", "recipe", "mesh",
        ],
    ),
    (
        "Multilingual & Memory",
        &[
            "lang-detect",
            "lang-pack",
            "lang-stats",
            "lang-inspect",
            "lang-tune",
            "remember",
            "recall",
        ],
    ),
    (
        "Import, Media & Diagnostics",
        &[
            "doctor",
            "bench",
            "cost",
            "cache-stats",
            "brand",
            "media-add",
            "media-list",
            "media-search",
            "media-info",
            "prune",
            "import",
        ],
    ),
];

fn print_grouped_help() {
    let cmd = Cli::command();
    if let Some(about) = cmd.get_about() {
        println!("{about}");
    }
    println!();
    println!("Usage: {} [OPTIONS] <COMMAND>", cmd.get_name());
    println!();
    for (heading, names) in HELP_GROUPS {
        println!("{heading}:");
        for name in *names {
            if *name == "help" {
                println!("  {name:<14} Print this message or the help of the given subcommand(s)");
                continue;
            }
            if let Some(sub) = cmd.get_subcommands().find(|s| s.get_name() == *name) {
                println!(
                    "  {name:<14} {}",
                    sub.get_about().map(|a| a.to_string()).unwrap_or_default()
                );
            }
        }
        println!();
    }
    println!("Options:");
    println!(
        "      --password <PASSWORD>  Password for sealed `.kiv` bundles (`KIVARA_PASSWORD` is also read)"
    );
    println!("  -h, --help                 Print help");
    println!("  -V, --version              Print version");
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root_help = args.len() == 1 && (args[0] == "--help" || args[0] == "-h");

    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("kivara=info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .init();

    // clap's derive expansion for the ~30 subcommands uses substantial stack;
    // run the parser, grouped help renderer and dispatcher on a generous stack.
    let worker = std::thread::Builder::new()
        .name("kivara-cli".to_string())
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            if root_help {
                print_grouped_help();
                return ExitCode::SUCCESS;
            }
            match run(Cli::parse()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("error: {error:#}");
                    ExitCode::FAILURE
                }
            }
        })
        .unwrap_or_else(|error| {
            eprintln!("error: failed to start CLI worker: {error}");
            std::process::exit(1);
        });
    worker.join().unwrap_or(ExitCode::FAILURE)
}

/// Bridges `kivara-embed` providers to the core pipeline's `BatchEmbedder`.
pub(crate) struct PipelineEmbedder(Arc<dyn EmbeddingProvider>);

impl BatchEmbedder for PipelineEmbedder {
    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    fn embed_batch(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, kivara_core::KivaraError> {
        self.0
            .embed(inputs)
            .map_err(|error| kivara_core::KivaraError::External(format!("{error}")))
    }
}

/// Turns a lazy ONNX load failure (model download, `ORT_DYLIB_PATH` DLL
/// mismatch, session init) into the actionable offline message.
///
/// `FastEmbedProvider::new` only reads static model metadata; the real
/// download/runtime load happens on the first `embed` call, deep inside
/// `pipeline::ingest_inputs`. Wrapping the provider at the CLI boundary means
/// every caller (`add`, `watch`, `bench`, `mcp`, `ui`) gets the same hint.
#[cfg(feature = "onnx")]
struct OnnxActionableEmbedder(Arc<dyn EmbeddingProvider>);

#[cfg(feature = "onnx")]
impl EmbeddingProvider for OnnxActionableEmbedder {
    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    fn dim(&self) -> usize {
        self.0.dim()
    }

    fn fallback_count(&self) -> usize {
        self.0.fallback_count()
    }

    fn embed(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, kivara_embed::EmbedError> {
        self.0.embed(inputs).map_err(|error| {
            kivara_embed::EmbedError::OfflineOnnx(offline_onnx_message(&error.to_string()))
        })
    }
}

/// Actionable guidance for a machine where the local ONNX model or runtime
/// cannot be loaded (no network, no cached model, mismatched `onnxruntime`
/// DLL). Kept as a pure function so the wording is regression-tested.
pub(crate) fn offline_onnx_message(reason: &str) -> String {
    format!(
        "Offline ONNX model/runtime unavailable: {reason}. Pass '--embedder hashing' for instant zero-download offline mode, or set KIVARA_HF_ENDPOINT / ORT_DYLIB_PATH."
    )
}

/// Wraps any ONNX load failure in the actionable offline message.
#[cfg(feature = "onnx")]
fn onnx_unavailable(error: impl std::fmt::Display) -> anyhow::Error {
    anyhow::anyhow!("{}", offline_onnx_message(&error.to_string()))
}

/// Selects the embedding provider. `preferred` overrides `KIVARA_EMBEDDER`;
/// accepted values are `onnx|gemini|openai|voyage|cohere|jina|ollama|hashing`.
/// Cloud providers are wrapped in [`AdaptiveFallbackEmbedder`] with a local
/// offline fallback of identical dimension.
pub(crate) fn select_embedder(
    preferred: Option<&str>,
) -> Result<(Arc<dyn EmbeddingProvider>, &'static str)> {
    let requested = preferred
        .map(str::to_string)
        .or_else(|| std::env::var("KIVARA_EMBEDDER").ok());
    let name = requested.as_deref().unwrap_or("auto");
    match kivara_embed::ProviderKind::parse(name) {
        Some(kind) if kind.is_remote() => {
            #[cfg(feature = "remote")]
            {
                let config = kivara_embed::ProviderConfig::from_env(kind);
                let remote =
                    kivara_embed::RestEmbedder::new(config).context("create remote embedder")?;
                #[cfg(feature = "mock")]
                {
                    let local =
                        HashingEmbedder::new(remote.dim()).context("create local fallback")?;
                    let mut adaptive = kivara_embed::AdaptiveFallbackEmbedder::new(
                        Arc::new(remote),
                        Arc::new(local),
                    )
                    .context("create adaptive embedder")?;
                    if let Some(timeout) = std::env::var("KIVARA_REMOTE_TIMEOUT_MS")
                        .ok()
                        .and_then(|value| value.parse::<u64>().ok())
                        .map(std::time::Duration::from_millis)
                    {
                        adaptive = adaptive.with_timeout(timeout);
                    }
                    Ok((Arc::new(adaptive), kind.as_str()))
                }
                #[cfg(not(feature = "mock"))]
                {
                    Ok((Arc::new(remote), kind.as_str()))
                }
            }
            #[cfg(not(feature = "remote"))]
            {
                bail!("kivara-embed was built without the `remote` feature")
            }
        }
        Some(kivara_embed::ProviderKind::Hashing) => {
            #[cfg(feature = "mock")]
            {
                let embedder =
                    HashingEmbedder::new(EMBED_DIM).context("create hashing embedder")?;
                Ok((Arc::new(embedder), "hashing"))
            }
            #[cfg(not(feature = "mock"))]
            {
                bail!("kivara-embed was built without the `mock` feature")
            }
        }
        Some(kivara_embed::ProviderKind::Onnx) => {
            #[cfg(feature = "onnx")]
            {
                // No extra `.context(...)`: the actionable offline message must
                // be the first thing the user sees.
                let embedder = onnx_embedder()?;
                Ok((Arc::new(OnnxActionableEmbedder(Arc::new(embedder))), "onnx"))
            }
            #[cfg(not(feature = "onnx"))]
            {
                bail!(
                    "{}",
                    offline_onnx_message("kivara-embed was built without the `onnx` feature")
                )
            }
        }
        Some(_) => bail!("unsupported provider: {name}"),
        None if name == "auto" => {
            // Default chain: onnx-local -> onnx -> hashing (first available).
            // A configured fallback stays graceful, but never silent: the
            // actionable hint tells the user how to get real ONNX embeddings.
            #[cfg(feature = "onnx")]
            match onnx_embedder() {
                Ok(embedder) => {
                    return Ok((Arc::new(OnnxActionableEmbedder(Arc::new(embedder))), "onnx"));
                }
                Err(error) => eprintln!("note: {error:#}"),
            }
            #[cfg(feature = "mock")]
            {
                let embedder =
                    HashingEmbedder::new(EMBED_DIM).context("create hashing embedder")?;
                Ok((Arc::new(embedder), "hashing"))
            }
            #[cfg(not(any(feature = "onnx", feature = "mock")))]
            {
                bail!(
                    "no embedding provider available; rebuild with the `mock` feature for an offline fallback"
                )
            }
        }
        None => bail!(
            "unknown provider: {name} (use onnx|gemini|openai|voyage|cohere|jina|ollama|hashing)"
        ),
    }
}

#[cfg(all(feature = "onnx", feature = "remote"))]
fn mirror_embedder() -> Result<kivara_embed::FastEmbedProvider> {
    // Restricted networks can set KIVARA_HF_ENDPOINT (e.g. https://hf-mirror.com)
    // or HF_ENDPOINT; files are fetched once into a local model directory and
    // the normal offline ONNX path is used afterwards.
    let mirror = kivara_embed::HfMirror::from_env();
    let base = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    let target = base
        .join(".kivara")
        .join("models")
        .join("bge-small-en-v1.5");
    mirror
        .fetch_files(
            "BAAI/bge-small-en-v1.5",
            &[
                "model.onnx",
                "tokenizer.json",
                "tokenizer_config.json",
                "config.json",
                "special_tokens_map.json",
            ],
            &target,
        )
        .context("download model from Hugging Face mirror")?;
    kivara_embed::FastEmbedProvider::from_local_model(&target, "Xenova/bge-small-en-v1.5", 384)
        .context("open mirrored onnx model")
}

#[cfg(feature = "onnx")]
fn onnx_embedder() -> Result<kivara_embed::FastEmbedProvider> {
    #[cfg(feature = "remote")]
    if std::env::var("KIVARA_HF_ENDPOINT").is_ok()
        && let Ok(provider) = mirror_embedder()
    {
        return Ok(provider);
    }
    // Fully offline deployments can point KIVARA_MODEL_DIR at a directory
    // containing model.onnx + tokenizer files.
    if let Ok(model_dir) = std::env::var("KIVARA_MODEL_DIR") {
        match kivara_embed::FastEmbedProvider::from_local_model(
            std::path::Path::new(&model_dir),
            "Xenova/bge-small-en-v1.5",
            384,
        ) {
            Ok(provider) => return Ok(provider),
            Err(error) => {
                eprintln!("(local onnx model at {model_dir} unusable: {error}; trying the hub)");
            }
        }
    }
    kivara_embed::FastEmbedProvider::new(kivara_embed::FastEmbedProvider::DEFAULT_MODEL)
        .map_err(onnx_unavailable)
}

/// Selects the cross-encoder reranker when one is available.
fn select_reranker() -> Option<Box<dyn kivara_embed::Reranker>> {
    #[cfg(feature = "onnx")]
    {
        match kivara_embed::FastEmbedReranker::new(kivara_embed::DEFAULT_RERANK_MODEL) {
            Ok(reranker) => return Some(Box::new(reranker)),
            Err(error) => eprintln!("(onnx reranker unavailable: {error}; skipping reranking)"),
        }
    }
    None
}

fn run(cli: Cli) -> Result<()> {
    let Cli { command, password } = cli;
    let password = password.as_deref();
    match command {
        Command::Init {
            path,
            quantize,
            interactive,
        } => {
            if interactive {
                vault_cmd::interactive_init(&path, quantize)?;
                return Ok(());
            }
            let storage = Storage::open_with_options(&path, quantize_options(quantize))
                .with_context(|| format!("open {}", path.display()))?;
            println!("Kivara index ready at {}", path.display());
            print_stats(&storage.stats()?);
        }
        Command::Add {
            path,
            inputs,
            recursive,
            quantize,
            collection,
            embedder: embedder_choice,
        } => {
            vault_cmd::with_bundle(&path, password, false, |storage| {
                let (embedder, backend) = select_embedder(embedder_choice.as_deref())?;
                println!("embedder: {backend} ({})", embedder.model_name());
                if files_missing(&inputs) {
                    println!("nothing to ingest.");
                    return Ok(());
                }
                // The content-addressed cache skips re-embedding unchanged text,
                // saving remote API cost and latency on re-indexing.
                let cached = bundle_cmd::CachedEmbedder::new(embedder.as_ref(), storage);
                let fallbacks_before = embedder.fallback_count();
                let summary = pipeline::ingest_inputs(
                    storage,
                    &cached,
                    &inputs,
                    recursive,
                    print_file_outcome,
                    collection.as_deref(),
                )?;
                if matches!(quantize, Some(QuantizeMode::Binary)) {
                    let converted = storage
                        .compact_embeddings_to_binary(embedder.model_name())
                        .context("compact embeddings to binary")?;
                    println!("binary quantization: {converted} vector(s) compacted to 1 bit");
                }
                let fallbacks = embedder.fallback_count().saturating_sub(fallbacks_before);
                if fallbacks > 0 {
                    println!("embedding fallbacks: {fallbacks} (served by local provider)");
                }
                let cache_count = storage.cached_embedding_count()?;
                if summary.vectors_persisted > 0 {
                    println!(
                        "vector index: {} nodes persisted",
                        summary.vectors_persisted
                    );
                }
                println!("embedding cache: {cache_count} content-addressed entries");
                println!(
                    "summary: {} indexed, {} deduplicated, {} failed",
                    summary.indexed, summary.deduplicated, summary.failed
                );
                if summary.failed > 0 {
                    bail!("{} file(s) could not be ingested", summary.failed);
                }
                Ok(())
            })?;
        }
        Command::Query {
            path,
            query,
            top_k,
            no_vector,
            no_rerank,
            no_graph_boost,
            collection,
            mmr_lambda,
            links,
            as_of,
            power_mode,
            recipe,
            agent,
        } => {
            if let Some(snapshot) = as_of.as_deref() {
                return vault_cmd::with_bundle(&path, password, false, |storage| {
                    kivara_core::Governance::new(storage).enforce(
                        &agent,
                        kivara_core::AgentAction::Search,
                        Some(query.as_str()),
                    )?;
                    governance_cmd::as_of_query(storage, snapshot, &query, top_k)
                });
            }
            let plan = match recipe.as_deref() {
                Some(name) => {
                    let storage = Storage::open(&path)?;
                    let active = kivara_core::RecipeStore::new(&storage).active(name)?;
                    active.plan_for(governance_cmd::power_mode(power_mode.as_deref()))
                }
                None => {
                    let default_recipe = kivara_core::RetrievalRecipe::new("default");
                    default_recipe.plan_for(governance_cmd::power_mode(power_mode.as_deref()))
                }
            };
            vault_cmd::with_bundle(&path, password, false, |storage| {
                let governance = kivara_core::Governance::new(storage);
                governance.enforce(
                    &agent,
                    kivara_core::AgentAction::Search,
                    Some(query.as_str()),
                )?;
                let (embedder, _backend) = select_embedder(None)?;
                if !links.is_empty() {
                    let vector = if no_vector || !plan.needs_vector() {
                        None
                    } else {
                        let mut vectors =
                            embedder.embed(&[query.as_str()]).context("embed query")?;
                        vectors.pop()
                    };
                    let filter = SearchFilter {
                        document_path: None,
                        collection: collection.clone(),
                        metadata: None,
                        embedding_model: Some(embedder.model_name().to_string()),
                        metric: None,
                    };
                    return governance_cmd::federated_query(
                        &path,
                        &links,
                        &query,
                        vector.as_deref(),
                        Some(&filter),
                        top_k,
                        &agent,
                    );
                }
                let vector = if no_vector || !plan.needs_vector() {
                    None
                } else {
                    let mut vectors = embedder.embed(&[query.as_str()]).context("embed query")?;
                    match vectors.pop() {
                        Some(vector) => Some(vector),
                        None => bail!("embedder returned no vector for the query"),
                    }
                };
                let filter = SearchFilter {
                    document_path: None,
                    collection: collection.clone(),
                    metadata: None,
                    embedding_model: Some(embedder.model_name().to_string()),
                    metric: None,
                };
                let fetch_k = top_k.saturating_mul(4).max(top_k + 4);
                let mut hits = match mmr_lambda {
                    Some(lambda) => storage.search_hybrid_with_mmr(
                        &query,
                        vector.as_deref(),
                        fetch_k,
                        Some(&filter),
                        !no_graph_boost && plan.graph_hops > 0,
                        lambda,
                    )?,
                    None => storage.search_hybrid_with_boost(
                        &query,
                        vector.as_deref(),
                        fetch_k,
                        Some(&filter),
                        !no_graph_boost && plan.graph_hops > 0,
                    )?,
                };

                if !no_rerank {
                    let contents: Vec<&str> = hits.iter().map(|hit| hit.content.as_str()).collect();
                    if let Some(reranker) = select_reranker() {
                        match reranker.rerank(&query, &contents, top_k) {
                            Ok(scored) => {
                                let reranked: Vec<_> = scored
                                    .into_iter()
                                    .filter_map(|scored| hits.get(scored.index).cloned())
                                    .collect();
                                hits = reranked;
                            }
                            Err(error) => {
                                eprintln!("(reranking failed: {error}; keeping hybrid order)")
                            }
                        }
                    }
                }
                hits.truncate(top_k);

                if hits.is_empty() {
                    println!("No results.");
                    return Ok(());
                }
                for (rank, hit) in hits.iter().enumerate() {
                    let hierarchy = if hit.hierarchy_path.is_empty() {
                        String::from("-")
                    } else {
                        hit.hierarchy_path.clone()
                    };
                    let security = storage.chunk_security(hit.chunk_id)?;
                    let marker = security.as_ref().map_or_else(
                        || {
                            kivara_core::provenance_marker(
                                kivara_core::TrustLevel::TrustedLocal,
                                "",
                            )
                        },
                        |entry| {
                            kivara_core::provenance_marker(entry.trust_level, &entry.provenance)
                        },
                    );
                    let _ = hierarchy;
                    println!(
                        "#{} [{}] score={:.4} {marker} {}",
                        rank + 1,
                        hit.source.as_str(),
                        hit.score,
                        kivara_core::format_citation(rank + 1, hit)
                    );
                    println!("   {}", preview(&hit.content, 160));
                }
                Ok(())
            })?;
        }
        Command::Serve {
            path,
            port,
            bind,
            token,
        } => {
            serve::run(path, port, bind, token, password)?;
        }
        Command::Chat {
            path,
            top_k,
            embedder,
        } => {
            chat::run(path, top_k, embedder.as_deref(), password)?;
        }
        Command::Ui { path, port, open } => {
            let session = ui_server::new_session(port);
            println!(
                "Kivara Studio → http://127.0.0.1:{port}/?token={}  (Ctrl+C to stop)",
                session.token
            );
            if open {
                vault_cmd::open_browser(&format!(
                    "http://127.0.0.1:{port}/?token={}",
                    session.token
                ));
            }
            vault_cmd::with_bundle_arc(&path, password, false, |storage| {
                let (embedder, backend) = select_embedder(None)?;
                println!("embedder: {backend} ({})", embedder.model_name());
                ui_server::serve(storage, embedder, session)?;
                Ok(())
            })?;
        }
        Command::Watch {
            dir,
            db,
            debounce_ms,
        } => {
            watch::run(dir, db, debounce_ms)?;
        }
        Command::Bench {
            chunks,
            queries,
            seed,
            quantize,
            scale,
        } => {
            let chunks = scale.unwrap_or(chunks);
            bench::run(chunks, queries, seed, quantize, scale.is_some())?;
        }
        Command::Stats { path, collection } => {
            vault_cmd::with_bundle(&path, password, false, |storage| {
                print_stats(&storage.stats_in_collection(collection.as_deref())?);
                Ok(())
            })?;
        }
        Command::Delete {
            path,
            db,
            collection,
        } => {
            let storage = Storage::open(&db).with_context(|| format!("open {}", db.display()))?;
            let removed = storage.delete_document_in_collection(&path, collection.as_deref())?;
            if removed {
                println!("deleted: {path}");
            } else {
                println!("not found: {path}");
            }
        }
        Command::Collections { path } => {
            let storage =
                Storage::open(&path).with_context(|| format!("open {}", path.display()))?;
            let collections = storage.collections()?;
            if collections.is_empty() {
                println!("(no documents yet)");
            }
            for collection in collections {
                println!("{collection}");
            }
        }
        Command::Doctor { path, repair } => {
            let storage =
                Storage::open(&path).with_context(|| format!("open {}", path.display()))?;
            let report = storage.diagnose()?;
            println!("kivara doctor — {}", path.display());
            println!(
                "  {} collection(s): {}",
                report.collections.len(),
                if report.collections.is_empty() {
                    "-".to_string()
                } else {
                    report.collections.join(", ")
                }
            );
            println!(
                "  documents {} · chunks {} · embeddings {} · entities {}",
                report.documents, report.chunks, report.embeddings, report.entities
            );
            if report.issues.is_empty() {
                println!("  [ok] healthy — no issues found");
            }
            for issue in &report.issues {
                println!(
                    "  [issue] [{}] {}{}",
                    issue.component,
                    issue.detail,
                    if issue.repairable {
                        " (repairable)"
                    } else {
                        ""
                    }
                );
            }
            if repair {
                let fixed = storage.repair()?;
                println!("  repairs applied: {fixed}");
                let after = storage.diagnose()?;
                if after.healthy {
                    println!("  [ok] healthy after repair — 100% recovered");
                } else {
                    bail!(
                        "{} non-repairable issue(s) remain (see above)",
                        after.issues.len()
                    );
                }
            } else if !report.healthy {
                println!("  run with --repair to fix repairable issues");
            }
        }
        Command::Ask {
            question,
            db,
            endpoint,
            model,
            top_k,
            embedder: embedder_choice,
        } => {
            ask::run(
                question,
                db,
                endpoint,
                model,
                top_k,
                embedder_choice.as_deref(),
                password,
            )?;
        }
        Command::Mcp { path } => {
            mcp::run(path, password)?;
        }
        Command::Migrate { path } => bundle_cmd::migrate(&path)?,
        Command::Snapshot { db, name, note } => {
            bundle_cmd::snapshot(&db, &name, &note)?;
        }
        Command::Snapshots { path } => bundle_cmd::snapshots(&path)?,
        Command::Diff {
            path,
            from,
            to,
            other,
            json,
        } => bundle_cmd::diff(&path, &from, to.as_deref(), other.as_deref(), json)?,
        Command::Rollback { db, name } => bundle_cmd::rollback(&db, &name)?,
        Command::Metric {
            path,
            collection,
            set,
        } => bundle_cmd::metric(&path, &collection, set.as_deref())?,
        Command::EvalAdd {
            db,
            query,
            expected,
            language,
            note,
        } => bundle_cmd::eval_add(&db, &query, &expected, &language, &note)?,
        Command::EvalList { path } => bundle_cmd::eval_list(&path)?,
        Command::EvalRemove { db, id } => bundle_cmd::eval_remove(&db, id)?,
        Command::Eval {
            path,
            k,
            baseline,
            no_vector,
        } => {
            let provider = if no_vector {
                None
            } else {
                let (embedder, backend) = select_embedder(None)?;
                println!("eval embedder: {backend} ({})", embedder.model_name());
                Some(embedder)
            };
            bundle_cmd::eval(
                &path,
                k,
                baseline.as_deref(),
                provider
                    .as_deref()
                    .map(|p| (p as &dyn EmbeddingProvider, "")),
            )?;
        }
        Command::ExportHtml { path, output } => bundle_cmd::export_html(&path, &output)?,
        Command::Annotate {
            db,
            query,
            verdict,
            document,
            chunk_id,
            note,
        } => bundle_cmd::annotate(&db, &query, &verdict, &document, chunk_id, &note)?,
        Command::Annotations { path, query } => {
            bundle_cmd::annotations(&path, query.as_deref())?;
        }
        Command::Observability { path } => bundle_cmd::observability(&path)?,
        Command::Cost {
            inputs,
            recursive,
            model,
            provider,
            price,
            batch_size,
        } => {
            let model = match provider.as_deref() {
                Some(name) => {
                    let kind = kivara_embed::ProviderKind::parse(name).ok_or_else(|| {
                        anyhow::anyhow!(
                            "unknown provider: {name} (use onnx|gemini|openai|voyage|cohere|jina|ollama|hashing)"
                        )
                    })?;
                    kivara_embed::ProviderConfig::from_env(kind).model
                }
                None => model,
            };
            bundle_cmd::cost(&inputs, recursive, &model, price, batch_size)?;
        }
        Command::CacheStats { path } => bundle_cmd::cache_stats(&path)?,
        Command::Brand => bundle_cmd::brand(),
        Command::MediaAdd {
            db,
            path,
            caption,
            collection,
            private,
        } => media_cmd::media_add(&db, &path, &caption, &collection, private)?,
        Command::MediaList {
            path,
            media_type,
            collection,
            json,
        } => media_cmd::media_list(&path, media_type.as_deref(), collection.as_deref(), json)?,
        Command::MediaSearch {
            path,
            query,
            top_k,
            media_type,
            caption_only,
        } => media_cmd::media_search(&path, &query, top_k, media_type.as_deref(), caption_only)?,
        Command::MediaInfo { path, id } => media_cmd::media_info(&path, id)?,
        Command::LangDetect { text } => media_cmd::lang_detect(&text)?,
        Command::LangPack {
            db,
            language,
            output,
            input,
            builtin,
        } => media_cmd::lang_pack(&db, &language, output.as_deref(), input.as_deref(), builtin)?,
        Command::LangStats { path } => media_cmd::lang_stats(&path)?,
        Command::LangInspect {
            path,
            query,
            expected,
            top_k,
            annotate,
        } => media_cmd::lang_inspect(&path, &query, &expected, top_k, annotate)?,
        Command::LangTune { db, language, k } => media_cmd::lang_tune(&db, &language, k)?,
        Command::Remember {
            db,
            episode,
            content,
            importance,
            trust,
            decay,
        } => media_cmd::remember(&db, &episode, &content, importance, trust, decay)?,
        Command::Recall { path, query, limit } => media_cmd::recall(&path, &query, limit)?,
        Command::Prune {
            db,
            confirm,
            max_candidates,
        } => media_cmd::prune(&db, confirm.as_deref(), max_candidates)?,
        Command::Seal { path, output, fast } => {
            vault_cmd::seal_bundle(&path, output.as_deref(), password, fast)?;
        }
        Command::Unseal { path, output } => {
            vault_cmd::unseal_bundle(&path, output.as_deref(), password)?;
        }
        Command::Sanitize { path } => {
            vault_cmd::sanitize_bundle(&path, password)?;
        }
        Command::Import {
            db,
            sources,
            format,
            collection,
            text_column,
            metadata_columns,
            has_header,
            delimiter,
            embedder,
        } => {
            let delimiter = match delimiter.as_str() {
                "," | "comma" => ',',
                "\t" | "tab" => '\t',
                other => bail!("unknown delimiter: {other} (use comma or tab)"),
            };
            vault_cmd::import_bundle(
                &db,
                &sources,
                format.as_deref(),
                collection.as_deref(),
                Some(text_column.as_str()),
                metadata_columns.as_deref(),
                has_header,
                delimiter,
                embedder.as_deref(),
                password,
            )?;
        }
        Command::Keygen { output } => governance_cmd::keygen(&output)?,
        Command::Sign { path, key } => governance_cmd::sign(&path, &key, password)?,
        Command::Verify { path } => governance_cmd::verify(&path, password)?,
        Command::Policy { path, show, set } => {
            if let Some(json) = set.as_deref() {
                governance_cmd::policy_set(&path, json, password)?;
            } else if show {
                governance_cmd::policy_show(&path, password)?;
            } else {
                bail!("pass --show or --set <json>");
            }
        }
        Command::Recipe {
            path,
            save,
            list,
            rollback,
            version,
            name,
        } => {
            if let Some(json) = save.as_deref() {
                governance_cmd::recipe_save(&path, &name, json)?;
            } else if let Some(name) = list.as_deref() {
                governance_cmd::recipe_list(&path, name)?;
            } else if let Some(name) = rollback.as_deref() {
                governance_cmd::recipe_rollback(&path, name, version)?;
            } else {
                bail!("pass --save, --list or --rollback");
            }
        }
        Command::Mesh { action } => match action {
            MeshAction::Serve { path, port, key } => {
                governance_cmd::mesh_serve(&path, port, &key)?;
            }
            MeshAction::Fetch {
                peer,
                name,
                output,
                trusted_key,
            } => {
                let address: SocketAddr = peer
                    .parse()
                    .with_context(|| format!("invalid peer address: {peer}"))?;
                governance_cmd::mesh_fetch(address, &name, trusted_key.as_deref(), &output)?;
            }
        },
    }
    Ok(())
}

fn files_missing(inputs: &[PathBuf]) -> bool {
    inputs.iter().all(|input| !input.exists())
}

/// Reports one ingestion result on stdout (indexed/deduplicated) or stderr
/// (failed), so batch output stays scannable without parsing structured logs.
pub(crate) fn print_file_outcome(outcome: &pipeline::FileOutcome) {
    match &outcome.status {
        pipeline::FileStatus::Indexed { chunks } => {
            println!("+ {}: {chunks} chunks", outcome.path.display());
        }
        pipeline::FileStatus::Deduplicated => {
            println!(
                "= {} (identical content already indexed)",
                outcome.path.display()
            );
        }
        pipeline::FileStatus::Failed { reason } => {
            eprintln!("! {}: {reason}", outcome.path.display());
        }
    }
}

/// Prints the bundle's durable counts with stable labels for CLI consumers;
/// omits the size line when no file backs the store.
pub(crate) fn print_stats(stats: &Stats) {
    println!("documents:      {}", stats.documents);
    println!("chunks:         {}", stats.chunks);
    println!("embeddings:     {}", stats.embeddings);
    println!("entities:       {}", stats.entities);
    println!("total chars:    {}", stats.total_chars);
    println!("schema version: {}", stats.schema_version);
    if let Some(bytes) = stats.file_bytes {
        println!("file size:      {bytes} bytes");
    }
}

/// Flattens a chunk to one terminal-friendly line for compact CLI listings,
/// truncating on a character boundary with an ellipsis when it is too long.
pub(crate) fn preview(content: &str, max_chars: usize) -> String {
    let flat = content.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max_chars {
        flat
    } else {
        let mut cut: String = flat.chars().take(max_chars).collect();
        cut.push('…');
        cut
    }
}

#[cfg(test)]
mod offline_onnx_tests {
    use super::{offline_onnx_message, onnx_unavailable};

    #[test]
    fn offline_onnx_error_is_actionable_and_names_both_escape_hatches() {
        let message = offline_onnx_message("could not load onnxruntime.dll");
        assert_eq!(
            message,
            "Offline ONNX model/runtime unavailable: could not load onnxruntime.dll. \
             Pass '--embedder hashing' for instant zero-download offline mode, \
             or set KIVARA_HF_ENDPOINT / ORT_DYLIB_PATH."
        );
        assert!(message.contains("--embedder hashing"));
        assert!(message.contains("KIVARA_HF_ENDPOINT"));
        assert!(message.contains("ORT_DYLIB_PATH"));
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn onnx_load_failure_is_wrapped_in_the_actionable_message() {
        let error = onnx_unavailable("model download failed: network unreachable");
        assert_eq!(
            error.to_string(),
            offline_onnx_message("model download failed: network unreachable")
        );
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn lazy_embed_failure_carries_the_actionable_hint() {
        use kivara_embed::{EmbedError, EmbeddingProvider};
        use std::sync::Arc;

        struct BrokenOnnx;
        impl EmbeddingProvider for BrokenOnnx {
            fn model_name(&self) -> &str {
                "BAAI/bge-small-en-v1.5"
            }
            fn dim(&self) -> usize {
                384
            }
            fn embed(&self, _: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
                Err(EmbedError::Backend(
                    "onnxruntime.dll is not a valid DLL".into(),
                ))
            }
        }

        let wrapped = super::OnnxActionableEmbedder(Arc::new(BrokenOnnx));
        let error = wrapped
            .embed(&["hello"])
            .expect_err("broken ONNX must fail");
        let message = error.to_string();
        assert!(
            message.starts_with("Offline ONNX model/runtime unavailable:"),
            "{message}"
        );
        assert!(
            message.contains("onnxruntime.dll is not a valid DLL"),
            "{message}"
        );
        assert!(message.contains("--embedder hashing"), "{message}");
        assert!(message.contains("ORT_DYLIB_PATH"), "{message}");
    }
}
