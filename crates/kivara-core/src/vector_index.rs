//! Pure-Rust HNSW (Hierarchical Navigable Small World) vector index.
//!
//! A compact, dependency-free HNSW implementation chosen deliberately over
//! C++-FFI crates so that `forbid(unsafe_code)` holds crate-wide and the
//! serialized graph is a plain byte blob we fully control — persisted directly
//! inside the `.kiv` SQLite file.
//!
//! Properties:
//! - cosine distance on L2-normalized copies of the supplied vectors;
//! - deterministic: the graph depends only on the insertion order, parameters
//!   and seed (xorshift64* level sampling), so builds are reproducible;
//! - `search` performs greedy descent through upper layers and an `ef`-wide
//!   beam search on layer 0.

use crate::error::{Result, StorageError};

/// Default number of bidirectional links per node on upper layers.
pub const DEFAULT_M: usize = 16;
/// Default beam width used while inserting.
pub const DEFAULT_EF_CONSTRUCTION: usize = 200;
/// Default beam width used while searching.
pub const DEFAULT_EF_SEARCH: usize = 128;
/// Default seed of the deterministic level sampler.
pub const DEFAULT_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

const MAGIC: &[u8; 4] = b"KVHX";
const FORMAT_VERSION: u32 = 1;
const NO_ENTRY: u32 = u32::MAX;
/// Hard sanity bound for decoded node levels.
const MAX_LEVEL_LIMIT: usize = 64;
/// Hard sanity bound for vector dimensionality (prevents allocation bombs on
/// untrusted `.kiv` index blobs).
const MAX_DIM_LIMIT: usize = 65_536;

/// Tunables of the HNSW graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HnswParams {
    /// Bidirectional links per node on layers > 0 (layer 0 uses `2 * m`).
    pub m: usize,
    /// Beam width during insertion.
    pub ef_construction: usize,
    /// Minimum beam width during search (raised to `k` when larger).
    pub ef_search: usize,
    /// Seed of the deterministic level sampler.
    pub seed: u64,
}

impl Default for HnswParams {
    fn default() -> Self {
        Self {
            m: DEFAULT_M,
            ef_construction: DEFAULT_EF_CONSTRUCTION,
            ef_search: DEFAULT_EF_SEARCH,
            seed: DEFAULT_SEED,
        }
    }
}

/// Total-ordered wrapper over a finite cosine distance, for heap use.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Dist(f32);

impl Eq for Dist {}

impl Ord for Dist {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .partial_cmp(&other.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    }
}

impl PartialOrd for Dist {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// xorshift64* — tiny deterministic PRNG, no external dependencies.
#[derive(Debug)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[0, 1)`.
    fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Debug)]
struct Node {
    chunk_id: i64,
    vector: Vec<f32>,
    /// `neighbors[layer]` holds the node's links on that layer; the node's
    /// level is `neighbors.len() - 1`.
    neighbors: Vec<Vec<u32>>,
}

/// An HNSW graph over chunks, searchable with cosine distance.
#[derive(Debug)]
pub struct HnswIndex {
    params: HnswParams,
    dim: usize,
    entry: Option<u32>,
    nodes: Vec<Node>,
}

impl HnswIndex {
    /// Creates an empty index.
    ///
    /// # Errors
    /// Fails on a zero dimension or non-positive graph parameters.
    pub fn new(dim: usize, params: HnswParams) -> Result<Self> {
        if dim == 0 {
            return Err(
                StorageError::InvalidIndex("dimension must be greater than zero".into()).into(),
            );
        }
        if params.m == 0 || params.ef_construction == 0 || params.ef_search == 0 {
            return Err(StorageError::InvalidIndex(
                "m, ef_construction and ef_search must be greater than zero".into(),
            )
            .into());
        }
        Ok(Self {
            params,
            dim,
            entry: None,
            nodes: Vec::new(),
        })
    }

    /// Dimensionality of vectors stored in this index.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of nodes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the index holds no nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// All chunk ids referenced by this graph (doctor integrity checks).
    pub fn chunk_ids(&self) -> impl Iterator<Item = i64> + '_ {
        self.nodes.iter().map(|node| node.chunk_id)
    }

    /// Inserts one vector, linking it into the graph.
    ///
    /// Deterministic: identical insertion sequences produce identical graphs.
    ///
    /// # Errors
    /// Fails on dimension mismatch or non-finite input.
    pub fn insert(&mut self, chunk_id: i64, vector: &[f32]) -> Result<()> {
        if vector.len() != self.dim {
            return Err(StorageError::InvalidIndex(format!(
                "vector dimension {} != index dimension {}",
                vector.len(),
                self.dim
            ))
            .into());
        }
        if vector.iter().any(|value| !value.is_finite()) {
            return Err(
                StorageError::InvalidIndex("vector contains non-finite values".into()).into(),
            );
        }
        let id = self.nodes.len() as u32;
        let level = self.sample_level(id);
        self.nodes.push(Node {
            chunk_id,
            vector: normalize(vector),
            neighbors: vec![Vec::new(); level + 1],
        });
        let Some(entry) = self.entry else {
            self.entry = Some(id);
            return Ok(());
        };
        let top = self.nodes[entry as usize].neighbors.len() - 1;
        let query: Vec<f32> = self.nodes[id as usize].vector.clone();
        let mut current = entry;
        // Descend deterministically through layers above the node's level.
        for layer in ((level + 1)..=top).rev() {
            current = self.greedy_step(&query, current, layer);
        }
        // Link the node on every layer it participates in.
        for layer in (0..=level.min(top)).rev() {
            let candidates =
                self.search_layer(&query, &[current], self.params.ef_construction, layer);
            let m_max = if layer == 0 {
                self.params.m * 2
            } else {
                self.params.m
            };
            let mut linked = 0usize;
            for (_, neighbor) in candidates.iter() {
                if *neighbor == id {
                    continue;
                }
                self.link(id, *neighbor, layer, m_max);
                linked += 1;
                if linked >= self.params.m {
                    break;
                }
            }
            if let Some((_, nearest)) = candidates.first() {
                current = *nearest;
            }
        }
        if level > top {
            self.entry = Some(id);
        }
        Ok(())
    }

    /// Approximate nearest-neighbour search: returns up to `k`
    /// `(chunk_id, cosine_distance)` pairs, nearest first.
    ///
    /// # Errors
    /// Fails on dimension mismatch or non-finite input.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<(i64, f32)>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        if query.len() != self.dim {
            return Err(StorageError::InvalidIndex(format!(
                "query dimension {} != index dimension {}",
                query.len(),
                self.dim
            ))
            .into());
        }
        if query.iter().any(|value| !value.is_finite()) {
            return Err(StorageError::InvalidIndex(
                "query vector contains non-finite values".into(),
            )
            .into());
        }
        let Some(entry) = self.entry else {
            return Ok(Vec::new());
        };
        let normalized = normalize(query);
        let mut current = entry;
        let top = self.nodes[entry as usize].neighbors.len() - 1;
        for layer in (1..=top).rev() {
            current = self.greedy_step(&normalized, current, layer);
        }
        let ef = self.params.ef_search.max(k);
        let mut beam = self.search_layer(&normalized, &[current], ef, 0);
        beam.truncate(k);
        Ok(beam
            .into_iter()
            .map(|(Dist(distance), node)| (self.nodes[node as usize].chunk_id, distance))
            .collect())
    }

    /// Serializes the graph into the `.kiv` index blob format.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.params.m as u32).to_le_bytes());
        out.extend_from_slice(&(self.params.ef_construction as u32).to_le_bytes());
        out.extend_from_slice(&(self.params.ef_search as u32).to_le_bytes());
        out.extend_from_slice(&self.params.seed.to_le_bytes());
        out.extend_from_slice(&(self.nodes.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.entry.unwrap_or(NO_ENTRY).to_le_bytes());
        for node in &self.nodes {
            out.extend_from_slice(&node.chunk_id.to_le_bytes());
            out.extend_from_slice(&((node.neighbors.len() - 1) as u32).to_le_bytes());
            for layer in &node.neighbors {
                out.extend_from_slice(&(layer.len() as u32).to_le_bytes());
                for &neighbor in layer {
                    out.extend_from_slice(&neighbor.to_le_bytes());
                }
            }
            for value in &node.vector {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        out
    }

    /// Decodes a blob produced by [`Self::encode`].
    ///
    /// # Errors
    /// Fails on any structural violation; callers are expected to rebuild.
    pub fn decode(blob: &[u8]) -> Result<Self> {
        struct Reader<'a> {
            data: &'a [u8],
            cursor: usize,
        }

        impl Reader<'_> {
            fn take(&mut self, len: usize) -> Result<&'_ [u8]> {
                let end = self
                    .cursor
                    .checked_add(len)
                    .filter(|&end| end <= self.data.len())
                    .ok_or_else(|| StorageError::InvalidIndex("truncated index blob".into()))?;
                let slice = &self.data[self.cursor..end];
                self.cursor = end;
                Ok(slice)
            }

            fn read_u32(&mut self) -> Result<u32> {
                let bytes = self.take(4)?;
                Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            }

            fn read_u64(&mut self) -> Result<u64> {
                let bytes = self.take(8)?;
                Ok(u64::from_le_bytes(bytes.try_into().map_err(|_| {
                    StorageError::InvalidIndex("unreadable u64".into())
                })?))
            }

            fn read_i64(&mut self) -> Result<i64> {
                let bytes = self.take(8)?;
                Ok(i64::from_le_bytes(bytes.try_into().map_err(|_| {
                    StorageError::InvalidIndex("unreadable i64".into())
                })?))
            }
        }

        let mut reader = Reader {
            data: blob,
            cursor: 0,
        };
        if reader.take(4)? != MAGIC {
            return Err(StorageError::InvalidIndex("bad index blob magic".into()).into());
        }
        let version = reader.read_u32()?;
        if version != FORMAT_VERSION {
            return Err(StorageError::InvalidIndex(format!(
                "unsupported index format version {version}"
            ))
            .into());
        }
        let dim = reader.read_u32()? as usize;
        if dim == 0 || dim > MAX_DIM_LIMIT {
            return Err(
                StorageError::InvalidIndex(format!("dimension {dim} out of bounds")).into(),
            );
        }
        let m = reader.read_u32()? as usize;
        let ef_construction = reader.read_u32()? as usize;
        let ef_search = reader.read_u32()? as usize;
        let seed = reader.read_u64()?;
        let params = HnswParams {
            m,
            ef_construction,
            ef_search,
            seed,
        };
        let node_count = reader.read_u32()?;
        // Allocation-safety: each node consumes at least
        // (chunk_id + level + one list length + dim) bytes in the blob, so a
        // node count that exceeds what the blob can physically contain is
        // rejected BEFORE allocating any vectors.
        let min_node_bytes = 8usize + 4 + 4 + dim * 4;
        let max_nodes_by_blob = blob.len() / min_node_bytes;
        if node_count as usize > max_nodes_by_blob {
            return Err(StorageError::InvalidIndex(format!(
                "node count {node_count} exceeds blob capacity {max_nodes_by_blob}"
            ))
            .into());
        }
        let entry_raw = reader.read_u32()?;
        let entry = if entry_raw == NO_ENTRY {
            None
        } else if (entry_raw as usize) < node_count as usize {
            Some(entry_raw)
        } else {
            return Err(StorageError::InvalidIndex("entry point out of range".into()).into());
        };
        let mut index = HnswIndex {
            params,
            dim,
            entry,
            nodes: Vec::with_capacity(node_count as usize),
        };
        for _ in 0..node_count {
            let chunk_id = reader.read_i64()?;
            let level = reader.read_u32()? as usize;
            if level > MAX_LEVEL_LIMIT {
                return Err(StorageError::InvalidIndex("implausible node level".into()).into());
            }
            let own = index.nodes.len() as u32;
            let mut neighbors = Vec::with_capacity(level + 1);
            for _ in 0..=level {
                let count = reader.read_u32()? as usize;
                if count > node_count as usize {
                    return Err(StorageError::InvalidIndex(
                        "neighbor list longer than graph".into(),
                    )
                    .into());
                }
                let mut layer_list = Vec::with_capacity(count);
                for _ in 0..count {
                    let neighbor = reader.read_u32()?;
                    if neighbor as usize >= node_count as usize {
                        return Err(
                            StorageError::InvalidIndex("neighbor id out of range".into()).into(),
                        );
                    }
                    if neighbor == own {
                        return Err(
                            StorageError::InvalidIndex("self-referential neighbor".into()).into(),
                        );
                    }
                    layer_list.push(neighbor);
                }
                neighbors.push(layer_list);
            }
            let byte_len = dim
                .checked_mul(4)
                .ok_or_else(|| StorageError::InvalidIndex("dimension overflow".into()))?;
            let vector_bytes = reader.take(byte_len)?;
            let vector = vector_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes))
                .collect();
            index.nodes.push(Node {
                chunk_id,
                vector,
                neighbors,
            });
        }
        if reader.cursor != blob.len() {
            return Err(StorageError::InvalidIndex("trailing bytes in index blob".into()).into());
        }
        Ok(index)
    }

    fn sample_level(&self, node_id: u32) -> usize {
        let mult = 1.0 / (self.params.m as f64).ln();
        let mut rng = Rng::new(self.params.seed.wrapping_add(node_id as u64));
        let unit = rng.next_unit();
        let unit = if unit <= 0.0 { f64::EPSILON } else { unit };
        ((-unit.ln()) * mult).floor() as usize
    }

    /// One greedy hop-chain across `layer`, moving to the closest neighbor of
    /// the current node until no neighbor is closer to the query.
    fn greedy_step(&self, query: &[f32], start: u32, layer: usize) -> u32 {
        let mut best = start;
        let mut best_distance = distance(query, &self.nodes[best as usize].vector);
        loop {
            let mut improved = false;
            for &neighbor in &self.nodes[best as usize].neighbors[layer] {
                let candidate_distance = distance(query, &self.nodes[neighbor as usize].vector);
                if candidate_distance < best_distance {
                    best_distance = candidate_distance;
                    best = neighbor;
                    improved = true;
                }
            }
            if !improved {
                return best;
            }
        }
    }

    /// Beam search on one layer: returns the `ef` closest candidates,
    /// ascending by distance.
    fn search_layer(
        &self,
        query: &[f32],
        entries: &[u32],
        ef: usize,
        layer: usize,
    ) -> Vec<(Dist, u32)> {
        let mut visited: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut frontier: std::collections::BinaryHeap<std::cmp::Reverse<(Dist, u32)>> =
            std::collections::BinaryHeap::new();
        let mut best: std::collections::BinaryHeap<(Dist, u32)> =
            std::collections::BinaryHeap::new();
        for &entry in entries {
            if visited.insert(entry) {
                let entry_distance = Dist(distance(query, &self.nodes[entry as usize].vector));
                frontier.push(std::cmp::Reverse((entry_distance, entry)));
                best.push((entry_distance, entry));
            }
        }
        while let Some(std::cmp::Reverse((candidate_distance, node))) = frontier.pop() {
            let worst = best
                .peek()
                .map_or(Dist(f32::INFINITY), |(distance, _)| *distance);
            if best.len() >= ef && candidate_distance > worst {
                break;
            }
            for &neighbor in &self.nodes[node as usize].neighbors[layer] {
                if !visited.insert(neighbor) {
                    continue;
                }
                let neighbor_distance =
                    Dist(distance(query, &self.nodes[neighbor as usize].vector));
                let worst = best
                    .peek()
                    .map_or(Dist(f32::INFINITY), |(distance, _)| *distance);
                if best.len() < ef || neighbor_distance < worst {
                    frontier.push(std::cmp::Reverse((neighbor_distance, neighbor)));
                    best.push((neighbor_distance, neighbor));
                    if best.len() > ef {
                        best.pop();
                    }
                }
            }
        }
        let mut results: Vec<(Dist, u32)> = best.into_iter().collect();
        results.sort();
        results
    }

    /// Adds a bidirectional link and prunes the neighbor's list to `m_max`,
    /// retaining the closest links.
    fn link(&mut self, from: u32, to: u32, layer: usize, m_max: usize) {
        if from == to || self.nodes[from as usize].neighbors[layer].contains(&to) {
            return;
        }
        self.nodes[from as usize].neighbors[layer].push(to);
        self.nodes[to as usize].neighbors[layer].push(from);
        if self.nodes[to as usize].neighbors[layer].len() > m_max {
            self.prune(to, layer, m_max);
        }
    }

    fn prune(&mut self, node: u32, layer: usize, m_max: usize) {
        let center = std::mem::take(&mut self.nodes[node as usize].vector);
        let mut scored: Vec<(Dist, u32)> = self.nodes[node as usize].neighbors[layer]
            .iter()
            .map(|&neighbor| {
                (
                    Dist(distance(&center, &self.nodes[neighbor as usize].vector)),
                    neighbor,
                )
            })
            .collect();
        scored.sort();
        scored.truncate(m_max);
        self.nodes[node as usize].neighbors[layer] =
            scored.into_iter().map(|(_, neighbor)| neighbor).collect();
        self.nodes[node as usize].vector = center;
    }
}

/// Cosine distance (`1 - similarity`) for normalized, finite vectors.
fn distance(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
    }
    (1.0 - dot).clamp(0.0, 2.0)
}

/// L2-normalized copy; zero vectors pass through unchanged.
fn normalize(vector: &[f32]) -> Vec<f32> {
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 && norm.is_finite() {
        vector.iter().map(|value| value / norm).collect()
    } else {
        vector.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expect_ok<T, E: std::fmt::Debug>(result: std::result::Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(err) => panic!("expected success, got: {err:?}"),
        }
    }

    #[test]
    fn empty_index_searches_to_nothing() {
        let index = expect_ok(HnswIndex::new(8, HnswParams::default()));
        assert!(index.is_empty());
        assert!(expect_ok(index.search(&[0.0; 8], 5)).is_empty());
    }

    #[test]
    fn insert_validates_input() {
        let mut index = expect_ok(HnswIndex::new(4, HnswParams::default()));
        assert!(index.insert(1, &[1.0, 2.0]).is_err(), "dimension mismatch");
        assert!(
            index.insert(1, &[1.0, f32::NAN, 0.0, 0.0]).is_err(),
            "non-finite"
        );
        assert!(HnswIndex::new(0, HnswParams::default()).is_err());
        assert!(
            HnswIndex::new(
                4,
                HnswParams {
                    m: 0,
                    ..HnswParams::default()
                }
            )
            .is_err()
        );
    }

    #[test]
    fn tiny_index_finds_exact_nearest() {
        let mut index = expect_ok(HnswIndex::new(3, HnswParams::default()));
        expect_ok(index.insert(1, &[1.0, 0.0, 0.0]));
        expect_ok(index.insert(2, &[0.0, 1.0, 0.0]));
        expect_ok(index.insert(3, &[0.9, 0.1, 0.0]));
        let hits = expect_ok(index.search(&[1.0, 0.05, 0.0], 2));
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, 1, "nearest chunk must rank first");
        let hits = expect_ok(index.search(&[0.0, 1.0, 0.0], 1));
        assert_eq!(hits[0].0, 2);
    }

    #[test]
    fn recall_tracks_brute_force_on_clustered_data() {
        let dim = 16;
        let mut rng = Rng::new(42);
        let params = HnswParams {
            m: 16,
            ef_construction: 200,
            ef_search: 128,
            seed: 7,
        };
        let mut index = expect_ok(HnswIndex::new(dim, params));
        let mut corpus: Vec<(i64, Vec<f32>)> = Vec::new();
        for cluster in 0..8u64 {
            let center: Vec<f32> = (0..dim).map(|_| rng.next_unit() as f32 - 0.5).collect();
            for point in 0..60u64 {
                let vector: Vec<f32> = center
                    .iter()
                    .map(|c| c + (rng.next_unit() as f32 - 0.5) * 0.35)
                    .collect();
                let id = (cluster * 60 + point) as i64;
                expect_ok(index.insert(id, &vector));
                corpus.push((id, normalize(&vector)));
            }
        }
        assert_eq!(index.len(), 8 * 60);

        let mut overlap_total = 0usize;
        let queries = 25usize;
        for q in 0..queries {
            let base = &corpus[(q * 17) % corpus.len()].1;
            let raw: Vec<f32> = base
                .iter()
                .map(|c| c + (rng.next_unit() as f32 - 0.5) * 0.1)
                .collect();
            let query = normalize(&raw);
            let approx: Vec<i64> = expect_ok(index.search(&query, 10))
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            let mut brute: Vec<(Dist, i64)> = corpus
                .iter()
                .map(|(id, vector)| (Dist(distance(&query, vector)), *id))
                .collect();
            brute.sort();
            let brute_ids: Vec<i64> = brute.into_iter().take(10).map(|(_, id)| id).collect();
            overlap_total += approx.iter().filter(|id| brute_ids.contains(id)).count();
        }
        let recall = overlap_total as f32 / (queries * 10) as f32;
        assert!(recall >= 0.85, "HNSW recall too low: {recall}");
    }

    #[test]
    fn identical_insertion_order_yields_identical_graphs() {
        let params = HnswParams {
            m: 8,
            ef_construction: 64,
            ef_search: 32,
            seed: 11,
        };
        let mut first = expect_ok(HnswIndex::new(6, params.clone()));
        let mut second = expect_ok(HnswIndex::new(6, params));
        let mut rng = Rng::new(99);
        for id in 0..120i64 {
            let vector: Vec<f32> = (0..6).map(|_| rng.next_unit() as f32 - 0.5).collect();
            expect_ok(first.insert(id, &vector));
            expect_ok(second.insert(id, &vector));
        }
        assert_eq!(
            first.encode(),
            second.encode(),
            "graphs must be reproducible"
        );
        let hits_first = expect_ok(first.search(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 5));
        let hits_second = expect_ok(second.search(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 5));
        assert_eq!(hits_first, hits_second);
    }

    #[test]
    fn encode_decode_roundtrip_preserves_search_results() {
        let params = HnswParams {
            m: 8,
            ef_construction: 64,
            ef_search: 64,
            seed: 3,
        };
        let mut index = expect_ok(HnswIndex::new(5, params));
        let mut rng = Rng::new(4242);
        for id in 0..200i64 {
            let vector: Vec<f32> = (0..5).map(|_| rng.next_unit() as f32 - 0.5).collect();
            expect_ok(index.insert(id, &vector));
        }
        let blob = index.encode();
        let decoded = expect_ok(HnswIndex::decode(&blob));
        assert_eq!(decoded.dim(), index.dim());
        assert_eq!(decoded.len(), index.len());
        for q in 0..10 {
            let query: Vec<f32> = (0..5).map(|_| rng.next_unit() as f32 - 0.5).collect();
            let original = expect_ok(index.search(&query, 8));
            let restored = expect_ok(decoded.search(&query, 8));
            assert_eq!(
                original, restored,
                "query {q} results must match after roundtrip"
            );
        }
    }

    #[test]
    fn decode_rejects_corrupt_blobs() {
        assert!(HnswIndex::decode(b"garbage").is_err());
        let mut index = expect_ok(HnswIndex::new(4, HnswParams::default()));
        expect_ok(index.insert(1, &[1.0, 0.0, 0.0, 0.0]));
        let blob = index.encode();
        assert!(
            HnswIndex::decode(&blob[..blob.len() - 3]).is_err(),
            "truncated blob"
        );
        let mut tampered = blob.clone();
        let last = tampered.len() - 1;
        tampered[last] = tampered[last].wrapping_add(200);
        // Trailing/tampered bytes are either rejected or still structurally
        // valid; a hard error is only guaranteed for structural violations.
        let _ = HnswIndex::decode(&tampered);
    }
}
