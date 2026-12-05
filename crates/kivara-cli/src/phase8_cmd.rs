//! Phase 8 CLI commands: multimodal assets, low-resource language sandbox,
//! agentic episodic memory and adaptive index pruning.

use std::path::Path;

use anyhow::{Context, Result, bail};
use kivara_core::lang_sandbox::{
    LanguageRouter, TuningPackage, TuningSample, amharic_starter_pack, builtin_pack,
    detect_language, export_tuning_pack, import_tuning_pack, inspect_match, summarize_cases,
    tune_weights,
};
use kivara_core::media::{MediaFilter, MediaLimits, MediaType};
use kivara_core::phase8::MediaInput;
use kivara_core::storage::Storage;
use kivara_embed::{HashingMultimodalEmbedder, Modality, MultimodalEmbedder};
use serde_json::json;

fn open(path: &Path) -> Result<Storage> {
    Storage::open(path).with_context(|| format!("open {}", path.display()))
}

fn short(content: &str, max_chars: usize) -> String {
    let flat = content.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max_chars {
        flat
    } else {
        let mut cut: String = flat.chars().take(max_chars).collect();
        cut.push('…');
        cut
    }
}

fn modality_of(media_type: MediaType) -> Modality {
    match media_type {
        MediaType::Image => Modality::Image,
        MediaType::Audio => Modality::Audio,
        MediaType::Video => Modality::Video,
    }
}

/// `kivara media-add`: probe, compress and index one media asset.
pub(crate) fn media_add(
    db: &Path,
    path: &Path,
    caption: &str,
    collection: &str,
    private: bool,
) -> Result<()> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("asset");
    let storage = open(db)?;
    let input = MediaInput {
        name,
        bytes: &bytes,
        caption,
        collection,
        visibility: if private { "private" } else { "public" },
        limits: MediaLimits::default(),
    };
    let id = storage.add_media(&input)?;
    let detail = storage
        .media(id)?
        .context("media asset missing after insert")?;
    let modality = modality_of(detail.record.metadata.media_type);
    let embedder = HashingMultimodalEmbedder::default();
    let vector = embedder.embed_media(modality, &bytes, caption)?;
    storage.set_media_vector(id, embedder.model_name(), &vector)?;
    println!(
        "media #{}: {} · {} · {} bytes → {} stored · {}×{} · {} segments",
        id,
        detail.record.document_path,
        detail.record.metadata.mime,
        detail.record.metadata.byte_size,
        detail.asset.stored_bytes,
        detail.record.metadata.width.unwrap_or(0),
        detail.record.metadata.height.unwrap_or(0),
        detail.record.metadata.segments,
    );
    println!(
        "shared-space vector: {} dims ({}), thumbnail: {} bytes",
        vector.len(),
        embedder.model_name(),
        detail.asset.thumbnail.len(),
    );
    Ok(())
}

/// `kivara media-list`: list assets with optional media-type filter.
pub(crate) fn media_list(
    path: &Path,
    media_type: Option<&str>,
    collection: Option<&str>,
    as_json: bool,
) -> Result<()> {
    let storage = open(path)?;
    let filter = MediaFilter {
        media_type: media_type.and_then(MediaType::parse),
        collection: collection.map(str::to_string),
        ..MediaFilter::default()
    };
    let records = storage.list_media(&filter, 1_000)?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&records)?);
        return Ok(());
    }
    for record in &records {
        println!(
            "#{} [{}] {} · {} · {:?} · {} bytes",
            record.id,
            record.metadata.media_type.as_str(),
            record.document_path,
            record.collection,
            (record.metadata.width, record.metadata.height),
            record.metadata.byte_size,
        );
    }
    println!("{} media asset(s)", records.len());
    Ok(())
}

/// `kivara media-search`: cross-modal `text → image/audio/video` retrieval.
pub(crate) fn media_search(
    path: &Path,
    query: &str,
    top_k: usize,
    media_type: Option<&str>,
    caption_only: bool,
) -> Result<()> {
    let storage = open(path)?;
    let embedder = HashingMultimodalEmbedder::default();
    let vector = embedder.embed_text(&[query])?.remove(0);
    let filter = MediaFilter {
        media_type: media_type.and_then(MediaType::parse),
        public_only: true,
        ..MediaFilter::default()
    };
    let hits = if caption_only {
        storage.search_cross_modal(None, Some(query), &filter, top_k)?
    } else {
        storage.search_cross_modal(Some(&vector), Some(query), &filter, top_k)?
    };
    if hits.is_empty() {
        println!("No media results.");
        return Ok(());
    }
    for (rank, hit) in hits.iter().enumerate() {
        println!(
            "#{} [{}] score={:.4} {} ({}) · {}",
            rank + 1,
            hit.lane,
            hit.score,
            hit.document_path,
            hit.metadata.media_type.as_str(),
            hit.metadata.caption,
        );
    }
    Ok(())
}

/// `kivara media-info`: inspect one stored asset.
pub(crate) fn media_info(path: &Path, id: i64) -> Result<()> {
    let storage = open(path)?;
    let detail = storage.media(id)?.context("media asset not found")?;
    let segments = detail.asset.segments();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "id": detail.record.id,
            "document_path": detail.record.document_path,
            "collection": detail.record.collection,
            "metadata": detail.record.metadata,
            "content_hash": detail.record.content_hash,
            "stored_bytes": detail.record.stored_bytes,
            "compression": detail.asset.compression,
            "thumbnail_bytes": detail.asset.thumbnail.len(),
            "model": detail.record.model,
            "has_vector": detail.record.has_vector,
            "visibility": detail.record.visibility,
            "segments": segments,
        }))?
    );
    Ok(())
}

/// `kivara lang-detect`: show script/language detection and the routed recipe.
pub(crate) fn lang_detect(text: &str) -> Result<()> {
    let detected = detect_language(text);
    let recipe = LanguageRouter::select_for_text(text, None);
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "code": detected.code,
            "script": detected.script.as_str(),
            "confidence": detected.confidence,
            "letters": detected.letters,
            "recipe": recipe,
        }))?
    );
    Ok(())
}

/// `kivara lang-pack`: import/export/list `.kiv-tune.json` packages.
pub(crate) fn lang_pack(
    db: &Path,
    language: &str,
    output: Option<&Path>,
    input: Option<&Path>,
    builtin: bool,
) -> Result<()> {
    let storage = open(db)?;
    if let Some(input) = input {
        let package =
            import_tuning_pack(input).with_context(|| format!("import {}", input.display()))?;
        let name = package.language.clone();
        storage.set_tuning_pack(&package)?;
        println!(
            "imported tuning pack `{name}` ({} stopwords, {} synonyms)",
            package.stopwords.len(),
            package.synonyms.len()
        );
        return Ok(());
    }
    if builtin {
        let pack = amharic_starter_pack();
        let target = output.unwrap_or_else(|| Path::new("amharic.kiv-tune.json"));
        export_tuning_pack(target, &pack)?;
        println!(
            "exported built-in Amharic starter pack → {}",
            target.display()
        );
        return Ok(());
    }
    if let Some(output) = output {
        let package = storage
            .tuning_pack(language)?
            .or_else(|| builtin_pack(language))
            .with_context(|| format!("no tuning pack for `{language}`"))?;
        export_tuning_pack(output, &package)?;
        println!("exported tuning pack `{language}` → {}", output.display());
        return Ok(());
    }
    let packs = storage.list_tuning_packs()?;
    let display = if packs.is_empty() {
        "(none)".to_string()
    } else {
        packs.join(", ")
    };
    println!("stored tuning packs: {display}");
    Ok(())
}

/// `kivara lang-stats`: language/sandbox statistics for a bundle.
pub(crate) fn lang_stats(path: &Path) -> Result<()> {
    let storage = open(path)?;
    let stats = storage.language_stats(50_000)?;
    let phase8 = storage.phase8_stats()?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "language": stats,
            "phase8": phase8,
        }))?
    );
    Ok(())
}

/// `kivara lang-inspect`: inspect one low-scoring match and annotate it.
pub(crate) fn lang_inspect(
    path: &Path,
    query: &str,
    expected: &str,
    top_k: usize,
    annotate: bool,
) -> Result<()> {
    let storage = open(path)?;
    let detected = detect_language(query);
    let pack = storage
        .tuning_pack(&detected.code)?
        .or_else(|| builtin_pack(&detected.code));
    let hits = storage.search_lexical_lang(query, top_k, pack.as_ref())?;
    let ranked: Vec<(String, f32)> = hits
        .iter()
        .map(|hit| (hit.document_path.clone(), hit.score))
        .collect();
    let case = inspect_match(query, expected, &ranked, 0.5, top_k);
    let report = summarize_cases(std::slice::from_ref(&case), top_k, 0.5);
    if annotate {
        let verdict = if case.verdict == "good" {
            "good"
        } else {
            "bad"
        };
        storage.add_annotation(query, None, expected, verdict, "lang-inspect")?;
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "case": case,
            "report": report,
            "annotated": annotate,
            "tuning_pack": pack.as_ref().map(|value| value.display_name.clone()),
        }))?
    );
    Ok(())
}

/// `kivara lang-tune`: grid-search lane weights from stored eval cases.
pub(crate) fn lang_tune(db: &Path, language: &str, k: usize) -> Result<()> {
    let storage = open(db)?;
    let base: TuningPackage = storage
        .tuning_pack(language)?
        .or_else(|| builtin_pack(language))
        .unwrap_or_default();
    let cases = storage.eval_cases()?;
    if cases.is_empty() {
        bail!("no eval cases stored; add some with `kivara eval-add` first");
    }
    let embedder = HashingMultimodalEmbedder::default();
    let mut samples = Vec::new();
    for case in &cases {
        let vector = embedder.embed_text(&[case.query.as_str()])?.remove(0);
        let lexical = storage.search_lexical_lang(&case.query, k, Some(&base))?;
        // A bundle indexed with a different embedding dimension simply has no
        // matching vector lane; the sandbox degrades gracefully.
        let vector_hits = storage.search_vector(&vector, k, None).unwrap_or_default();
        let graph = storage.search_hybrid_with_boost(&case.query, None, k, None, true)?;
        let mut candidates = std::collections::BTreeMap::new();
        for (lane, list) in [
            ("bm25", &lexical),
            ("vector", &vector_hits),
            ("graph", &graph),
        ] {
            for (rank, hit) in list.iter().enumerate() {
                let entry = candidates
                    .entry(hit.document_path.clone())
                    .or_insert([0.0f64; 3]);
                let index = match lane {
                    "bm25" => 0,
                    "vector" => 1,
                    _ => 2,
                };
                entry[index] = 1.0 / (1.0 + rank as f64);
            }
        }
        samples.push(TuningSample {
            expected_id: case.expected_id.clone(),
            candidates: candidates
                .into_iter()
                .map(|(id, scores)| (id, scores[0], scores[1], scores[2]))
                .collect(),
        });
    }
    let outcome = tune_weights(&samples, &base);
    let mut tuned = outcome.package.clone();
    tuned.builtin = false;
    tuned.notes = format!(
        "auto-tuned from {} annotated eval case(s); MRR {:.4}",
        samples.len(),
        outcome.score
    );
    storage.set_tuning_pack(&tuned)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "language": tuned.language,
            "evaluated": outcome.evaluated,
            "mrr": outcome.score,
            "weights": {
                "bm25": tuned.bm25_weight,
                "vector": tuned.vector_weight,
                "graph": tuned.graph_weight,
            },
            "samples": samples.len(),
        }))?
    );
    Ok(())
}

/// `kivara remember`: store one agent episode.
pub(crate) fn remember(
    db: &Path,
    episode: &str,
    content: &str,
    importance: f64,
    trust: f64,
    decay: f64,
) -> Result<()> {
    let storage = open(db)?;
    let id = storage.remember_episode(episode, content, importance, decay, trust)?;
    println!(
        "remembered episode #{id} in `{episode}` (importance={importance}, trust={trust}, decay={decay})"
    );
    Ok(())
}

/// `kivara recall`: time-decayed episodic recall.
pub(crate) fn recall(path: &Path, query: &str, limit: usize) -> Result<()> {
    let storage = open(path)?;
    let scored = storage.recall_episodes(query, limit)?;
    if scored.is_empty() {
        println!("No episodes recalled.");
        return Ok(());
    }
    for (rank, item) in scored.iter().enumerate() {
        println!(
            "#{} score={:.4} (recency×importance×trust×relevance={:.4}) [{}] {}",
            rank + 1,
            item.score,
            item.relevance,
            item.entry.episode_id,
            short(&item.entry.content, 100),
        );
    }
    Ok(())
}

/// `kivara prune`: dry-run preview or approval-gated execution.
pub(crate) fn prune(db: &Path, confirm: Option<&str>, max_candidates: usize) -> Result<()> {
    let storage = open(db)?;
    match confirm {
        None => {
            let policy = kivara_core::PrunePolicy {
                max_candidates,
                ..kivara_core::PrunePolicy::default()
            };
            let preview = storage.prune_preview(&policy)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "dry_run": true,
                    "requires_approval": preview.requires_approval,
                    "total_low_value": preview.total,
                    "candidates": preview.candidates,
                    "estimated_reclaimed_bytes": preview.estimated_reclaimed_bytes,
                    "approval_token": preview.approval_token,
                    "next_step": format!("kivara prune --confirm {}", preview.approval_token),
                }))?
            );
        }
        Some(token) => {
            let outcome = storage.prune_apply(token)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "removed": outcome.removed,
                    "reclaimed_bytes": outcome.reclaimed_bytes,
                    "token": outcome.token,
                }))?
            );
        }
    }
    Ok(())
}
