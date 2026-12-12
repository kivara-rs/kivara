//! Multimodal and agent-memory integration tests.
//!
//! Covers additive schema v6 migration, pure-Rust media probing and bounded
//! payloads, cross-modal search with media filters, Ethiopic/Amharic lexical
//! retrieval and `.kiv-tune.json` roundtrips, agentic episodic memory with
//! time decay, and approval-gated adaptive index pruning.

use std::fs;

use kivara_core::chunker::{Chunk, DocKind};
use kivara_core::lang_sandbox::{
    LanguageRouter, TuningPackage, amharic_starter_pack, build_fts_query, detect_language,
    detect_script, export_tuning_pack, import_tuning_pack, normalize_ethiopic, tokenize,
};
use kivara_core::media::{
    MediaAsset, MediaFilter, MediaLimits, MediaType, build_media_asset, compress_payload,
    decompress_payload, make_thumbnail, probe_media,
};
use kivara_core::memory::{MemoryEntry, PrunePolicy};
use kivara_core::storage::{SCHEMA_VERSION, Storage};
use kivara_core::{MediaInput, Script};
use kivara_embed::{HashingMultimodalEmbedder, Modality, MultimodalEmbedder};
use serde_json::json;

fn expect_ok<T, E: std::fmt::Debug>(result: std::result::Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(err) => panic!("expected success, got: {err:?}"),
    }
}

fn temp(name: &str) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = expect_ok(tempfile::tempdir());
    let path = dir.path().join(name);
    (dir, path)
}

fn chunk(seq: usize, content: &str) -> Chunk {
    Chunk {
        seq,
        content: content.to_string(),
        hierarchy_path: vec!["Guide".into()],
        heading_level: None,
        char_len: content.chars().count(),
        token_estimate: content.chars().count() / 4,
        metadata: json!({ "kind": "text" }),
    }
}

fn png_bytes() -> Vec<u8> {
    expect_ok(make_thumbnail("phase8-image", &MediaLimits::default()))
}

fn wav_bytes(duration_ms: u64) -> Vec<u8> {
    let byte_rate = 8_000u32;
    let data_size = (duration_ms * u64::from(byte_rate) / 1_000) as u32;
    let mut bytes = Vec::with_capacity(44 + data_size as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_size).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&8u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_size.to_le_bytes());
    bytes.resize(44 + data_size as usize, 0);
    bytes
}

fn add_asset(
    storage: &Storage,
    name: &str,
    bytes: &[u8],
    caption: &str,
    collection: &str,
    private: bool,
) -> i64 {
    let input = MediaInput {
        name,
        bytes,
        caption,
        collection,
        visibility: if private { "private" } else { "public" },
        limits: MediaLimits::default(),
    };
    let id = expect_ok(storage.add_media(&input));
    let detail = expect_ok(storage.media(id)).expect("media present");
    let modality = match detail.record.metadata.media_type {
        MediaType::Image => Modality::Image,
        MediaType::Audio => Modality::Audio,
        MediaType::Video => Modality::Video,
    };
    let embedder = HashingMultimodalEmbedder::default();
    let vector = expect_ok(embedder.embed_media(modality, bytes, caption));
    expect_ok(storage.set_media_vector(id, embedder.model_name(), &vector));
    id
}

// ---------------------------------------------------------------------------
// Schema v8 + legacy compatibility
// ---------------------------------------------------------------------------

#[test]
fn schema_v8_is_additive_and_legacy_files_still_open() {
    let (_dir, path) = temp("legacy.kivra");
    let storage = expect_ok(Storage::open(&path));
    let stats = expect_ok(storage.stats());
    assert_eq!(stats.schema_version, SCHEMA_VERSION);
    assert_eq!(SCHEMA_VERSION, 8);

    // All v6 tables exist and start empty.
    let phase8 = expect_ok(storage.phase8_stats());
    assert_eq!(phase8.media.total, 0);
    assert_eq!(phase8.episodes, 0);
    assert_eq!(phase8.tuning_packs, 0);

    // Content written through the legacy path is visible through `.kiv`.
    expect_ok(storage.add_document(
        "notes.md",
        DocKind::Markdown,
        "legacy content survives v6",
        &[chunk(0, "legacy content survives v6")],
    ));
    drop(storage);

    let primary = _dir.path().join("legacy.kiv");
    let reopened = expect_ok(Storage::open(&primary));
    assert_eq!(expect_ok(reopened.stats()).documents, 1);
    assert_eq!(expect_ok(reopened.stats()).schema_version, SCHEMA_VERSION);
}

// ---------------------------------------------------------------------------
// Media probing, bounds and zero-copy streaming
// ---------------------------------------------------------------------------

#[test]
fn media_probe_extracts_structured_metadata_with_bounds() {
    let png = png_bytes();
    let metadata = expect_ok(probe_media(
        "photo.png",
        &png,
        "snowy peak",
        &MediaLimits::default(),
    ));
    assert_eq!(metadata.media_type, MediaType::Image);
    assert_eq!(metadata.mime, "image/png");
    assert_eq!(metadata.width, Some(32));
    assert_eq!(metadata.height, Some(32));
    assert_eq!(metadata.caption, "snowy peak");

    let wav = wav_bytes(1_250);
    let metadata = expect_ok(probe_media(
        "clip.wav",
        &wav,
        "rain",
        &MediaLimits::default(),
    ));
    assert_eq!(metadata.media_type, MediaType::Audio);
    assert_eq!(metadata.duration_ms, Some(1_250));

    let strict = MediaLimits {
        max_asset_bytes: 8,
        ..MediaLimits::default()
    };
    assert!(probe_media("photo.png", &png, "peak", &strict).is_err());

    let low_pixels = MediaLimits {
        max_pixels: 16,
        ..MediaLimits::default()
    };
    assert!(probe_media("photo.png", &png, "peak", &low_pixels).is_err());
}

#[test]
fn bounded_compression_and_thumbnail_roundtrip() {
    let limits = MediaLimits::default();
    let png = png_bytes();
    let asset: MediaAsset = expect_ok(build_media_asset("photo.png", &png, "peak", &limits));
    assert_eq!(asset.compression, "zlib");
    assert!(asset.stored_bytes <= png.len() + 64);
    assert_eq!(expect_ok(asset.decompress(&limits)), png);
    assert!(asset.thumbnail.starts_with(&[0x89, b'P', b'N', b'G']));

    let streamed: usize = asset.stream(7).map(<[u8]>::len).sum();
    assert_eq!(streamed, asset.stored_bytes);

    let tiny = MediaLimits {
        max_decompressed_bytes: 4,
        max_stored_bytes: 4,
        ..MediaLimits::default()
    };
    assert!(decompress_payload(asset.payload(), &tiny).is_err());
    assert!(compress_payload(&png, &tiny).is_err());
}

// ---------------------------------------------------------------------------
// Cross-modal retrieval + media filters
// ---------------------------------------------------------------------------

#[test]
fn cross_modal_text_to_media_and_metadata_filters() {
    let storage = expect_ok(Storage::open_in_memory());
    let image = png_bytes();
    let audio = wav_bytes(2_000);
    let image_id = add_asset(
        &storage,
        "mountain.png",
        &image,
        "snowy mountain peak",
        "travel",
        false,
    );
    let audio_id = add_asset(
        &storage,
        "storm.wav",
        &audio,
        "thunder storm rainfall",
        "field",
        false,
    );
    let _private_id = add_asset(
        &storage,
        "secret.png",
        &image,
        "snowy mountain peak",
        "travel",
        true,
    );

    let embedder = HashingMultimodalEmbedder::default();
    let query = expect_ok(embedder.embed_text(&["mountain"]));
    let query = query.first().expect("vector");

    let hits = expect_ok(storage.search_cross_modal(
        Some(query.as_slice()),
        Some("mountain"),
        &MediaFilter {
            public_only: true,
            ..MediaFilter::default()
        },
        10,
    ));
    assert!(!hits.is_empty());
    assert!(hits.iter().all(|hit| hit.id != _private_id));
    assert!(hits.iter().any(|hit| hit.id == image_id));

    let audio_hits = expect_ok(storage.search_cross_modal(
        None,
        Some("thunder"),
        &MediaFilter {
            media_type: Some(MediaType::Audio),
            ..MediaFilter::default()
        },
        10,
    ));
    assert!(audio_hits.iter().any(|hit| hit.id == audio_id));
    assert!(
        audio_hits
            .iter()
            .all(|hit| hit.metadata.media_type == MediaType::Audio)
    );

    let duration = expect_ok(storage.search_cross_modal(
        None,
        Some("thunder"),
        &MediaFilter {
            min_duration_ms: Some(1_500),
            max_duration_ms: Some(2_500),
            ..MediaFilter::default()
        },
        10,
    ));
    assert!(duration.iter().any(|hit| hit.id == audio_id));
    let too_long = expect_ok(storage.search_cross_modal(
        None,
        Some("thunder"),
        &MediaFilter {
            min_duration_ms: Some(10_000),
            ..MediaFilter::default()
        },
        10,
    ));
    assert!(too_long.is_empty());

    let resolution = expect_ok(storage.search_cross_modal(
        Some(query.as_slice()),
        Some("mountain"),
        &MediaFilter {
            min_width: Some(32),
            max_height: Some(32),
            ..MediaFilter::default()
        },
        10,
    ));
    assert!(resolution.iter().any(|hit| hit.id == image_id));
    let wrong_resolution = expect_ok(storage.search_cross_modal(
        Some(query.as_slice()),
        Some("mountain"),
        &MediaFilter {
            min_width: Some(1_000),
            ..MediaFilter::default()
        },
        10,
    ));
    assert!(wrong_resolution.is_empty());

    let collection = expect_ok(storage.list_media(
        &MediaFilter {
            collection: Some("travel".into()),
            public_only: true,
            ..MediaFilter::default()
        },
        10,
    ));
    assert_eq!(collection.len(), 1);
    assert_eq!(collection[0].id, image_id);

    assert!(
        expect_ok(storage.search_cross_modal(None, None, &MediaFilter::default(), 10)).is_empty()
    );
}

#[test]
fn media_detail_streams_and_privacy_can_be_flipped() {
    let storage = expect_ok(Storage::open_in_memory());
    let id = add_asset(
        &storage,
        "clip.png",
        &png_bytes(),
        "caption",
        "default",
        false,
    );
    let detail = expect_ok(storage.media(id)).expect("media present");
    assert!(detail.vector.is_some_and(|vector| !vector.is_empty()));
    assert_eq!(detail.asset.metadata.media_type, MediaType::Image);
    assert!(detail.asset.stored_bytes > 0);

    assert!(expect_ok(storage.set_media_visibility(id, "private")));
    let hidden = expect_ok(storage.list_media(
        &MediaFilter {
            public_only: true,
            ..MediaFilter::default()
        },
        10,
    ));
    assert!(hidden.is_empty());
    let all = expect_ok(storage.list_media(&MediaFilter::default(), 10));
    assert_eq!(all.len(), 1);
}

// ---------------------------------------------------------------------------
// Amharic / low-resource language sandbox
// ---------------------------------------------------------------------------

#[test]
fn ethiopic_detection_normalization_and_fts_query() {
    let amharic = "ሰላም ዓለም። ይህ ሙከራ ነው፣ አዎ፤ ቀጥል።";
    let detected = detect_language(amharic);
    assert_eq!(detected.script, Script::Ethiopic);
    assert_eq!(detected.code, "am");
    assert!(detected.letters > 10);
    assert_eq!(detect_script(amharic), Script::Ethiopic);

    let normalized = normalize_ethiopic(amharic);
    assert!(!normalized.contains('።'));
    assert!(!normalized.contains('፣'));
    assert!(!normalized.contains('፤'));

    let tokens = tokenize(amharic, Script::Ethiopic, &[]);
    assert!(tokens.len() >= 6);
    assert!(tokens.iter().all(|token| !token.is_empty()));
    assert!(tokens.iter().all(|token| !token.contains('።')));

    let package = amharic_starter_pack();
    let query = build_fts_query("የሙከራ ጥያቄ", Some(&package));
    assert!(!query.is_empty());
    assert!(query.contains(" OR "));
    assert!(query.contains('"'));

    // Pure-Latin text still routes to Latin.
    assert_eq!(
        detect_language("hybrid BM25 retrieval").script,
        Script::Latin
    );
}

#[test]
fn language_router_selects_recipes_per_script_and_media() {
    let am = detect_language("ሰላም ዓለም");
    let recipe = LanguageRouter::select(&am, None);
    assert!(!recipe.model_id.is_empty());
    assert!(!recipe.reason.is_empty());
    assert!(recipe.dimension > 0);

    let image = LanguageRouter::select_for_text("mountain", Some(MediaType::Image));
    assert_eq!(image.recipe, "text-image-shared-space");
    let audio = LanguageRouter::select_for_text("transcript", Some(MediaType::Audio));
    assert_eq!(audio.recipe, "audio-transcript-then-text");
}

#[test]
fn amharic_lexical_and_hybrid_retrieval() {
    let storage = expect_ok(Storage::open_in_memory());
    let text = "ሰላም ዓለም። የአማርኛ ፍለጋ ሙከራ፣ ውጤት አዎ፤";
    expect_ok(storage.add_document(
        "amharic.md",
        DocKind::Markdown,
        text,
        &[
            chunk(0, text),
            chunk(1, "completely unrelated english notes"),
        ],
    ));

    let package = amharic_starter_pack();
    let lexical = expect_ok(storage.search_lexical_lang("አማርኛ ፍለጋ", 5, Some(&package)));
    assert!(!lexical.is_empty());
    assert_eq!(lexical[0].document_path, "amharic.md");

    let hybrid = expect_ok(storage.search_hybrid_lang("አማርኛ ፍለጋ", None, 5, &package));
    assert!(!hybrid.is_empty());
    assert_eq!(hybrid[0].source, kivara_core::SearchSource::Hybrid);

    let stats = expect_ok(storage.language_stats(100));
    assert!(stats.per_language.contains_key("am"));
    assert!(stats.per_script.contains_key("ethiopic"));
    assert!(stats.low_resource >= 1);
}

#[test]
fn tuning_package_json_and_file_roundtrip_and_bundle_storage() {
    let source: TuningPackage = amharic_starter_pack();
    let json = expect_ok(source.to_json());
    assert!(json.contains(kivara_core::TUNE_FORMAT));
    let restored = expect_ok(TuningPackage::from_json(&json));
    assert_eq!(restored.language, source.language);
    assert_eq!(restored.synonyms, source.synonyms);
    assert_eq!(restored.bm25_weight, source.bm25_weight);

    let (_dir, path) = temp("am.kiv-tune.json");
    expect_ok(export_tuning_pack(&path, &source));
    let imported = expect_ok(import_tuning_pack(&path));
    assert_eq!(imported, source);
    assert_eq!(fs::read_to_string(&path).expect("read pack"), json);

    let storage = expect_ok(Storage::open_in_memory());
    expect_ok(storage.set_tuning_pack(&source));
    assert_eq!(
        expect_ok(storage.list_tuning_packs()),
        vec!["am".to_string()]
    );
    let stored = expect_ok(storage.tuning_pack("am")).expect("stored pack");
    assert_eq!(stored, source);
    assert!(expect_ok(storage.delete_tuning_pack("am")));
    assert!(expect_ok(storage.tuning_pack("am")).is_none());
}

// ---------------------------------------------------------------------------
// Episodic memory + adaptive pruning
// ---------------------------------------------------------------------------

#[test]
fn episodic_time_decay_and_storage_recall() {
    let now = 1_700_000_000i64;
    let entry = expect_ok(MemoryEntry::new(
        1,
        "session",
        "retry policy",
        1.0,
        0.05,
        1.0,
        now,
    ));
    let fresh = entry.score(now, 1.0);
    let old = entry.score(now + 30 * 86_400, 1.0);
    assert!(fresh > old);

    let storage = expect_ok(Storage::open_in_memory());
    let id = expect_ok(storage.remember_episode("sess-1", "retry policy notes", 0.9, 0.01, 0.8));
    assert!(id > 0);
    let episodes = expect_ok(storage.episodes(10));
    assert_eq!(episodes.len(), 1);
    assert_eq!(episodes[0].episode_id, "sess-1");
    assert!(expect_ok(storage.touch_episode(id)));
    assert_eq!(expect_ok(storage.episodes(10))[0].access_count, 1);

    let recalled = expect_ok(storage.recall_episodes("retry policy", 10));
    assert_eq!(recalled.len(), 1);
    assert!(recalled[0].relevance > 0.0);
    assert!(recalled[0].score > 0.0);
    let merged = expect_ok(storage.consolidate_episodes(1.0));
    assert_eq!(merged.merged, 0);
    assert_eq!(expect_ok(storage.phase8_stats()).episodes, 1);
}

#[test]
fn prune_dry_run_requires_token_and_is_single_use() {
    let storage = expect_ok(Storage::open_in_memory());
    expect_ok(storage.add_document(
        "prune.md",
        DocKind::Markdown,
        "source",
        &[
            chunk(0, "duplicate content here"),
            chunk(1, "duplicate content here"),
            chunk(2, "tiny"),
            chunk(
                3,
                "a long and valuable paragraph that should survive pruning",
            ),
        ],
    ));
    let before = expect_ok(storage.stats()).chunks;

    let preview = expect_ok(storage.prune_preview(&PrunePolicy::default()));
    assert!(preview.requires_approval);
    assert!(!preview.approval_token.is_empty());
    assert!(preview.total >= 3);
    assert_eq!(expect_ok(storage.stats()).chunks, before);

    assert!(storage.prune_apply("not-a-token").is_err());
    let outcome = expect_ok(storage.prune_apply(&preview.approval_token));
    assert_eq!(outcome.removed, preview.candidates.len());
    assert_eq!(
        expect_ok(storage.stats()).chunks,
        before - preview.candidates.len() as i64
    );
    // The approval token is consumed by the confirmed execution.
    assert!(storage.prune_apply(&preview.approval_token).is_err());

    // The dry-run audit row is replaced by the confirmed execution row.
    let ops = expect_ok(storage.phase8_stats()).prune_operations;
    assert_eq!(ops, 1);
}
