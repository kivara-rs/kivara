//! Automatic chunk healing: incremental re-embedding after partial edits.
//!
//! When a document path is re-indexed, a naive implementation deletes every
//! chunk and re-embeds the whole document. Kivara instead fingerprints chunks
//! with BLAKE3, aligns the old and new chunk sequences, and reuses stored
//! embeddings for chunks that are byte-identical **and** not adjacent to a
//! change. Changed chunks and their immediate boundary neighbors are
//! re-embedded, which keeps overlap/context windows consistent without paying
//! for redundant remote API calls.

/// Maximum forward shift allowed when aligning a new chunk to an old one.
/// Bounded so alignment stays O(n) and cannot silently pair distant chunks.
const MAX_ALIGN_SHIFT: usize = 8;

/// BLAKE3 fingerprint of one chunk's content.
#[must_use]
pub fn chunk_fingerprint(content: &str) -> String {
    blake3::hash(content.as_bytes()).to_hex().to_string()
}

/// Alignment decisions for one re-index operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealPlan {
    /// For each **new** chunk index: `true` when its stored embedding may be
    /// reused from the aligned old chunk.
    pub reuse: Vec<bool>,
    /// For each new chunk index: the aligned old chunk index, if any.
    pub old_index: Vec<Option<usize>>,
    /// Number of new chunks that differ from the aligned old chunk.
    pub changed: usize,
    /// Number of unchanged chunks invalidated only because they neighbor a
    /// change (the "boundary neighbors" re-embedded for context safety).
    pub boundary: usize,
    /// Number of chunks whose embeddings are reused verbatim.
    pub reused: usize,
}

impl HealPlan {
    /// Whether at least one chunk survives with its embedding intact.
    #[must_use]
    pub fn has_reuse(&self) -> bool {
        self.reused > 0
    }

    /// Number of new chunks that need a fresh embedding call.
    #[must_use]
    pub fn needs_embedding(&self) -> usize {
        self.reuse.iter().filter(|reuse| !**reuse).count()
    }
}

/// Plans which embeddings to reuse for a re-indexed document.
///
/// Alignment is a bounded greedy two-pointer walk over BLAKE3 fingerprints:
/// for every new chunk we look up to [`MAX_ALIGN_SHIFT`] old chunks ahead for
/// an identical fingerprint. This tolerates insertions/deletions at the head
/// or middle of a document without a full O(n·m) LCS table. A chunk that has
/// no aligned twin is *changed*; its immediate neighbors are also forced to
/// re-embed so shifted overlap windows never keep a stale vector.
#[must_use]
pub fn plan_healing(old: &[String], new: &[String]) -> HealPlan {
    let mut old_index: Vec<Option<usize>> = vec![None; new.len()];
    let mut matched = vec![false; new.len()];
    let mut cursor = 0usize;

    for (index, fingerprint) in new.iter().enumerate() {
        if cursor >= old.len() {
            break;
        }
        let upper = (cursor + MAX_ALIGN_SHIFT + 1).min(old.len());
        if let Some(offset) = old[cursor..upper]
            .iter()
            .position(|candidate| candidate == fingerprint)
        {
            let found = cursor + offset;
            matched[index] = true;
            old_index[index] = Some(found);
            cursor = found + 1;
        }
    }

    let mut changed = vec![false; new.len()];
    for (index, is_matched) in matched.iter().enumerate() {
        if !is_matched {
            changed[index] = true;
        }
    }
    // Boundary neighbors: one chunk on each side of every changed chunk.
    let mut boundary = vec![false; new.len()];
    for (index, is_changed) in changed.iter().enumerate() {
        if *is_changed {
            if index > 0 && matched[index - 1] && !changed[index - 1] {
                boundary[index - 1] = true;
            }
            if index + 1 < new.len() && matched[index + 1] && !changed[index + 1] {
                boundary[index + 1] = true;
            }
        }
    }

    let reuse: Vec<bool> = matched
        .iter()
        .zip(changed.iter())
        .zip(boundary.iter())
        .map(|((is_matched, is_changed), is_boundary)| *is_matched && !*is_changed && !*is_boundary)
        .collect();

    HealPlan {
        changed: changed.iter().filter(|flag| **flag).count(),
        boundary: boundary.iter().filter(|flag| **flag).count(),
        reused: reuse.iter().filter(|flag| **flag).count(),
        reuse,
        old_index,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hashes(contents: &[&str]) -> Vec<String> {
        contents
            .iter()
            .map(|text| chunk_fingerprint(text))
            .collect()
    }

    #[test]
    fn identical_documents_reuse_every_embedding() {
        let old = hashes(&["alpha", "beta", "gamma", "delta"]);
        let plan = plan_healing(&old, &old);
        assert_eq!(plan.reused, 4);
        assert_eq!(plan.changed, 0);
        assert_eq!(plan.boundary, 0);
        assert_eq!(plan.needs_embedding(), 0);
        assert_eq!(plan.old_index, vec![Some(0), Some(1), Some(2), Some(3)]);
        assert!(plan.has_reuse());
    }

    #[test]
    fn single_middle_edit_reembeds_chunk_and_neighbors() {
        let old = hashes(&["a", "b", "c", "d", "e"]);
        let new = hashes(&["a", "b", "CHANGED", "d", "e"]);
        let plan = plan_healing(&old, &new);
        assert_eq!(plan.changed, 1);
        // index 1 and 3 are the immediate boundary neighbors.
        assert_eq!(plan.boundary, 2);
        assert_eq!(plan.reused, 2);
        assert_eq!(plan.reuse, vec![true, false, false, false, true]);
        assert_eq!(plan.needs_embedding(), 3);
    }

    #[test]
    fn insertion_at_head_is_aligned_with_bounded_lookahead() {
        let old = hashes(&["a", "b", "c"]);
        let new = hashes(&["NEW", "a", "b", "c"]);
        let plan = plan_healing(&old, &new);
        assert_eq!(plan.changed, 1);
        assert_eq!(plan.reused, 2);
        assert_eq!(plan.old_index, vec![None, Some(0), Some(1), Some(2)]);
    }

    #[test]
    fn empty_old_document_requires_full_embedding() {
        let new = hashes(&["a", "b"]);
        let plan = plan_healing(&[], &new);
        assert_eq!(plan.changed, 2);
        assert_eq!(plan.reused, 0);
        assert_eq!(plan.needs_embedding(), 2);
        assert!(!plan.has_reuse());
    }

    #[test]
    fn empty_new_document_is_a_noop() {
        let old = hashes(&["a"]);
        let plan = plan_healing(&old, &[]);
        assert_eq!(plan.reuse, Vec::<bool>::new());
        assert_eq!(plan.needs_embedding(), 0);
    }

    #[test]
    fn unrelated_documents_reuse_nothing() {
        let old = hashes(&["alpha", "beta", "gamma"]);
        let new = hashes(&["one", "two", "three"]);
        let plan = plan_healing(&old, &new);
        assert_eq!(plan.reused, 0);
        assert_eq!(plan.changed, 3);
    }

    #[test]
    fn fingerprint_is_stable_and_content_sensitive() {
        let first = chunk_fingerprint("hello world");
        let second = chunk_fingerprint("hello world");
        let third = chunk_fingerprint("hello worlds");
        assert_eq!(first, second);
        assert_ne!(first, third);
        assert_eq!(first.len(), 64);
    }
}
