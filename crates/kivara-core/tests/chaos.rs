//! Property-based chaos tests: arbitrary and adversarial inputs must never
//! panic. `Err`, empty results and `false` are acceptable outcomes; crashes are not.

use kivara_core::filter::{MetadataFilter, Scalar};
use kivara_core::vector_index::{HnswIndex, HnswParams};
use kivara_core::{AutoChunker, Chunker};
use proptest::prelude::*;

proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(512))]

    /// Arbitrary byte slices fed to the KVHX deserializer must never panic:
    /// `Err(_)` is always an acceptable outcome.
    #[test]
    fn kvhx_decode_never_panics_on_arbitrary_bytes(blob in proptest::collection::vec(any::<u8>(), 0..400)) {
        let _ = HnswIndex::decode(&blob);
    }

    /// Bit-flips and truncations of a *valid* blob must never panic either.
    #[test]
    fn kvhx_decode_survives_bit_flips(flip in 0usize..400, delta in any::<u8>()) {
        let mut index = HnswIndex::new(8, HnswParams::default()).expect("valid params");
        for id in 0..3i64 {
            let vector: Vec<f32> = (0..8).map(|d| ((id * 10 + d) as f32) - 12.0).collect();
            index.insert(id, &vector).expect("valid vector");
        }
        let mut blob = index.encode();
        if !blob.is_empty() {
            let position = flip % blob.len();
            blob[position] ^= delta | 1; // guarantee a change
        }
        let _ = HnswIndex::decode(&blob);
    }

    /// Arbitrary UTF-8 (emojis, RTL scripts, null bytes, control characters,
    /// massive lines, weird fences) must never panic the chunker, and every
    /// chunk must uphold the documented bounds.
    #[test]
    fn chunker_never_panics_and_upholds_bounds(text in text_strategy()) {
        let chunker = AutoChunker::default();
        let chunks = chunker.chunk(&text).expect("chunking must not fail");
        for (index, chunk) in chunks.iter().enumerate() {
            prop_assert_eq!(chunk.seq, index);
            prop_assert!(!chunk.content.trim().is_empty(), "chunks are never empty");
            prop_assert_eq!(chunk.char_len, chunk.content.chars().count());
            prop_assert!(chunk.token_estimate >= 1);
        }
        // Content preservation: every 2+ character alphanumeric token of the
        // input must survive into some chunk (whitespace normalization only).
        let joined = chunks
            .iter()
            .map(|chunk| chunk.content.as_str())
            .collect::<Vec<_>>()
            .join("\n")
            .to_lowercase();
        for token in text
            .split(|ch: char| !ch.is_alphanumeric())
            .filter(|token| token.chars().count() >= 2)
        {
            prop_assert!(
                joined.contains(&token.to_lowercase()),
                "token {token:?} was lost during chunking"
            );
        }
    }

    /// Random metadata-filter trees evaluated against random JSON objects
    /// must never panic (missing keys, wrong types, NaN numbers are fine).
    #[test]
    fn metadata_filter_never_panics(filter in filter_strategy(), metadata in metadata_strategy()) {
        let _ = filter.matches(&metadata);
    }
}

/// Mixed realistic + adversarial text lines: markdown fences, emojis, RTL
/// scripts (Arabic/Amharic), null bytes, blank lines, massive lines.
fn line() -> impl Strategy<Value = String> {
    prop_oneof![
        Just("# Heading".to_string()),
        Just("## Sub & §ection".to_string()),
        Just("```".to_string()),
        Just("```rust".to_string()),
        Just("plain body with ünïcödé 🎉🎉".to_string()),
        Just("كلمة عربية نص تجريبي".to_string()),
        Just("አማርኛ ጽሑፍ ሙከራ".to_string()),
        Just("\u{0}\u{1}null bytes".to_string()),
        Just("     ".to_string()),
        Just(String::new()),
        Just("- list item".to_string()),
        Just("---".to_string()),
        Just("> quote".to_string()),
        Just("|table|row|".to_string()),
        Just(format!("a{}", "b".repeat(900))),
        Just(format!("word {}", "").repeat(60)),
        any::<String>(),
    ]
}

fn text_strategy() -> impl Strategy<Value = String> {
    prop_oneof![
        any::<String>(),
        proptest::collection::vec(line(), 0..40).prop_map(|lines| lines.join("\n")),
        proptest::collection::vec(any::<char>(), 0..3000)
            .prop_map(|chars| chars.into_iter().collect()),
    ]
}

fn scalar() -> impl Strategy<Value = Scalar> {
    prop_oneof![
        prop::sample::select(vec![
            Scalar::String("code".into()),
            Scalar::String("text".into()),
            Scalar::String("rust".into()),
        ]),
        (0.0f64..100.0).prop_map(Scalar::Number),
        any::<f64>().prop_map(Scalar::Number),
        any::<bool>().prop_map(Scalar::Bool),
    ]
}

fn filter_key() -> impl Strategy<Value = String> {
    // A small key space so And/Or compositions actually intersect.
    prop::sample::select(vec![
        "kind".to_string(),
        "language".to_string(),
        "char_len".to_string(),
        "missing".to_string(),
    ])
}

fn leaf_filter() -> impl Strategy<Value = MetadataFilter> {
    prop_oneof![
        (filter_key(), scalar()).prop_map(|(key, value)| MetadataFilter::Eq { key, value }),
        (filter_key(), scalar()).prop_map(|(key, value)| MetadataFilter::Ne { key, value }),
        (filter_key(), scalar()).prop_map(|(key, value)| MetadataFilter::Gt { key, value }),
        (filter_key(), scalar()).prop_map(|(key, value)| MetadataFilter::Gte { key, value }),
        (filter_key(), scalar()).prop_map(|(key, value)| MetadataFilter::Lt { key, value }),
        (filter_key(), scalar()).prop_map(|(key, value)| MetadataFilter::Lte { key, value }),
        (filter_key(), proptest::collection::vec(scalar(), 0..4))
            .prop_map(|(key, values)| MetadataFilter::In { key, values }),
        (filter_key(), any::<String>())
            .prop_map(|(key, substring)| MetadataFilter::Contains { key, substring }),
    ]
}

fn filter_strategy() -> impl Strategy<Value = MetadataFilter> {
    // Fold 1-4 random leaves with alternating And/Or, optionally negated.
    // Uses prop_flat_map (dynamic generation) instead of a union over nested
    // prop_mapped strategies, which overflowed the stack on Windows.
    (0usize..4, any::<bool>()).prop_flat_map(|(count, negate)| {
        proptest::collection::vec(leaf_filter(), count.max(1)).prop_map(move |leaves| {
            let mut iter = leaves.into_iter();
            let mut current = iter.next().expect("non-empty vec");
            let mut use_and = true;
            for next in iter {
                current = if use_and {
                    MetadataFilter::and(current, next)
                } else {
                    MetadataFilter::or(current, next)
                };
                use_and = !use_and;
            }
            if negate {
                MetadataFilter::negated(current)
            } else {
                current
            }
        })
    })
}

fn metadata_strategy() -> impl Strategy<Value = serde_json::Value> {
    proptest::collection::hash_map(
        filter_key(),
        prop_oneof![
            any::<String>().prop_map(serde_json::Value::String),
            (0.0f64..100.0).prop_map(serde_json::Value::from),
            any::<bool>().prop_map(serde_json::Value::Bool),
            Just(serde_json::Value::Null),
        ],
        0..5,
    )
    .prop_map(|map| serde_json::Value::Object(map.into_iter().collect()))
}
