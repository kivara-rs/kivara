//! Composable linked `.kiv` bundles and cross-bundle graph links.
//!
//! [`LinkedBundles`] queries several bundles at once without copying or
//! merging their data. Each bundle keeps its own schema version, policy and
//! attestation; policy checks are applied per bundle before any search runs.
//! Results are fused with Reciprocal Rank Fusion and tagged with the alias
//! and path of their source bundle.
//!
//! Persistent [`CrossLink`] rows connect entities/chunks across bundles so
//! federated graph retrieval can hop between documents that live in
//! different files.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::governance::{AgentAction, BundlePolicy, Governance, GovernanceError};
use crate::search::{SearchFilter, SearchHit, SearchSource};
use crate::storage::Storage;
use crate::{KivaraError, Result};

/// Errors raised by the federation layer.
#[derive(Debug, Error)]
pub enum FederationError {
    /// A linked bundle has the same alias as another one.
    #[error("duplicate bundle alias: {0}")]
    DuplicateAlias(String),
    /// No bundle with this alias is linked.
    #[error("bundle alias not linked: {0}")]
    UnknownAlias(String),
    /// A federation operation was refused by a bundle's policy.
    #[error("federated access denied: {0}")]
    Policy(String),
}

/// Identity and isolation metadata of one linked bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleIdentity {
    /// Short name used in CLI output.
    pub alias: String,
    /// Backing file path.
    pub path: PathBuf,
    /// Schema version of the bundle.
    pub schema_version: u32,
    /// Policy embedded in the bundle.
    pub policy: BundlePolicy,
}

/// A search result tagged with the bundle it came from.
#[derive(Debug, Clone, PartialEq)]
pub struct FederatedHit {
    /// Alias of the owning bundle.
    pub alias: String,
    /// Path of the owning bundle.
    pub bundle_path: PathBuf,
    /// Chunk id inside the owning bundle.
    pub chunk_id: i64,
    /// Original hit.
    pub hit: SearchHit,
    /// Fused rank score (higher is better).
    pub score: f64,
    /// Lanes that contributed to the fused score.
    pub sources: Vec<SearchSource>,
}

/// A persistent link between chunks in two distinct bundles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrossLink {
    /// Row id.
    pub id: i64,
    /// Source bundle alias.
    pub src_bundle: String,
    /// Source chunk id.
    pub src_chunk: i64,
    /// Target bundle alias.
    pub dst_bundle: String,
    /// Target chunk id.
    pub dst_chunk: i64,
    /// Relationship label.
    pub relation: String,
    /// Human note.
    pub note: String,
}

/// One opened bundle in a federation.
#[derive(Debug, Clone)]
pub struct LinkedBundle {
    /// Isolation metadata.
    pub identity: BundleIdentity,
    /// Shared handle to the underlying bundle.
    pub storage: Arc<Storage>,
}

/// A read-only federation over several independent bundles.
#[derive(Debug, Clone)]
pub struct LinkedBundles {
    bundles: Vec<LinkedBundle>,
}

impl LinkedBundles {
    /// Opens `primary` plus every `--link` path, preserving their order.
    ///
    /// # Errors
    /// Fails on duplicate aliases, I/O errors or an unreadable bundle.
    pub fn open(primary: &Path, links: &[PathBuf]) -> Result<Self> {
        let mut paths = vec![primary.to_path_buf()];
        paths.extend(links.iter().cloned());
        let mut bundles = Vec::with_capacity(paths.len());
        let mut aliases = std::collections::BTreeSet::new();
        for (index, path) in paths.iter().enumerate() {
            let alias = if index == 0 {
                "primary".to_string()
            } else {
                path.file_stem()
                    .map(|stem| stem.to_string_lossy().into_owned())
                    .unwrap_or_else(|| format!("link-{index}"))
            };
            if !aliases.insert(alias.clone()) {
                return Err(FederationError::DuplicateAlias(alias).into());
            }
            let storage = Arc::new(Storage::open(path)?);
            let governance = Governance::new(&storage);
            let identity = BundleIdentity {
                alias,
                path: path.clone(),
                schema_version: storage.stats()?.schema_version,
                policy: governance.policy()?,
            };
            bundles.push(LinkedBundle { identity, storage });
        }
        Ok(Self { bundles })
    }

    /// Builds a federation from already-opened stores (useful for tests and
    /// in-process SDK clients).
    ///
    /// # Errors
    /// Fails on duplicate aliases or unreadable policies.
    pub fn from_stores(entries: Vec<(String, Arc<Storage>)>) -> Result<Self> {
        let mut aliases = std::collections::BTreeSet::new();
        let mut bundles = Vec::with_capacity(entries.len());
        for (alias, storage) in entries {
            if !aliases.insert(alias.clone()) {
                return Err(FederationError::DuplicateAlias(alias).into());
            }
            let identity = BundleIdentity {
                alias: alias.clone(),
                path: storage.path().map(Path::to_path_buf).unwrap_or_default(),
                schema_version: storage.stats()?.schema_version,
                policy: Governance::new(&storage).policy()?,
            };
            bundles.push(LinkedBundle { identity, storage });
        }
        Ok(Self { bundles })
    }

    /// Linked bundles in declaration order.
    #[must_use]
    pub fn bundles(&self) -> &[LinkedBundle] {
        &self.bundles
    }

    /// Number of linked bundles.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bundles.len()
    }

    /// `true` when no bundle is linked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bundles.is_empty()
    }

    /// Looks up one bundle by alias.
    #[must_use]
    pub fn bundle(&self, alias: &str) -> Option<&LinkedBundle> {
        self.bundles
            .iter()
            .find(|bundle| bundle.identity.alias == alias)
    }

    /// Searches every bundle and fuses the result ranks with RRF.
    ///
    /// `query_vector`, when supplied, enables the dense lane on bundles that
    /// have compatible embeddings; lexical results are always included.
    ///
    /// # Errors
    /// Fails when a bundle policy denies search or a search backend fails.
    pub fn search(
        &self,
        query: &str,
        query_vector: Option<&[f32]>,
        limit: usize,
        filter: Option<&SearchFilter>,
        agent: &str,
    ) -> Result<Vec<FederatedHit>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut scores: HashMap<(usize, i64), f64> = HashMap::new();
        let mut sources: HashMap<(usize, i64), Vec<SearchSource>> = HashMap::new();
        let mut details: HashMap<(usize, i64), SearchHit> = HashMap::new();
        const RRF_K: f64 = 60.0;
        for (bundle_index, linked) in self.bundles.iter().enumerate() {
            let governance = Governance::new(&linked.storage);
            match governance.enforce(agent, AgentAction::Search, Some(query)) {
                Ok(()) => {}
                Err(GovernanceError::PolicyDenied { reason, .. }) => {
                    return Err(FederationError::Policy(format!(
                        "{}: {reason}",
                        linked.identity.alias
                    ))
                    .into());
                }
                Err(error) => return Err(KivaraError::External(error.to_string())),
            }
            let lexical = linked
                .storage
                .search_lexical(query, limit.max(10), filter)?;
            for (rank, hit) in lexical.iter().enumerate() {
                let key = (bundle_index, hit.chunk_id);
                *scores.entry(key).or_insert(0.0) += 1.0 / (RRF_K + rank as f64 + 1.0);
                sources.entry(key).or_default().push(SearchSource::Lexical);
                details.entry(key).or_insert_with(|| hit.clone());
            }
            if let Some(vector) = query_vector {
                let dense = linked
                    .storage
                    .search_vector(vector, limit.max(10), filter)?;
                for (rank, hit) in dense.iter().enumerate() {
                    let key = (bundle_index, hit.chunk_id);
                    *scores.entry(key).or_insert(0.0) += 1.0 / (RRF_K + rank as f64 + 1.0);
                    sources.entry(key).or_default().push(SearchSource::Vector);
                    details.entry(key).or_insert_with(|| hit.clone());
                }
            }
        }
        let mut ranked: Vec<((usize, i64), f64)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut out = Vec::with_capacity(limit.min(ranked.len()));
        for (key, score) in ranked.into_iter().take(limit) {
            let Some(hit) = details.remove(&key) else {
                continue;
            };
            let linked = &self.bundles[key.0];
            out.push(FederatedHit {
                alias: linked.identity.alias.clone(),
                bundle_path: linked.identity.path.clone(),
                chunk_id: key.1,
                hit,
                score,
                sources: sources.remove(&key).unwrap_or_default(),
            });
        }
        Ok(out)
    }
}

/// Adds a deterministic graph boost to federated hits using cross links.
/// Weaker hits linked to stronger ones are promoted; leaders are unchanged.
#[must_use]
pub fn apply_graph_boost(
    mut hits: Vec<FederatedHit>,
    links: &[CrossLink],
    bonus: f64,
) -> Vec<FederatedHit> {
    if hits.is_empty() || links.is_empty() {
        return hits;
    }
    let mut scores: HashMap<String, f64> = HashMap::new();
    for hit in &hits {
        scores.insert(format!("{}:{}", hit.alias, hit.chunk_id), hit.score);
    }
    for hit in &mut hits {
        let peer_key = |link: &CrossLink| {
            if link.src_bundle == hit.alias && link.src_chunk == hit.chunk_id {
                Some(format!("{}:{}", link.dst_bundle, link.dst_chunk))
            } else if link.dst_bundle == hit.alias && link.dst_chunk == hit.chunk_id {
                Some(format!("{}:{}", link.src_bundle, link.src_chunk))
            } else {
                None
            }
        };
        // Only weaker hits are promoted: graph expansion should lift related
        // evidence without amplifying a result that already leads.
        let connected = links.iter().any(|link| {
            peer_key(link)
                .and_then(|key| scores.get(&key).copied())
                .is_some_and(|peer_score| peer_score > hit.score)
        });
        if connected {
            hit.score += bonus;
            if !hit.sources.contains(&SearchSource::Graph) {
                hit.sources.push(SearchSource::Graph);
            }
        }
    }
    hits.sort_by(|a, b| b.score.total_cmp(&a.score));
    hits
}

/// CRUD facade for persistent cross-bundle links.
#[derive(Debug, Clone, Copy)]
pub struct CrossLinks<'a> {
    storage: &'a Storage,
}

impl<'a> CrossLinks<'a> {
    /// Creates a link facade for `storage`.
    #[must_use]
    pub const fn new(storage: &'a Storage) -> Self {
        Self { storage }
    }

    /// Adds an idempotent cross-bundle link.
    ///
    /// # Errors
    /// Fails on empty identifiers or SQLite errors.
    pub fn add(
        &self,
        src_bundle: &str,
        src_chunk: i64,
        dst_bundle: &str,
        dst_chunk: i64,
        relation: &str,
        note: &str,
    ) -> Result<()> {
        if src_bundle.trim().is_empty() || dst_bundle.trim().is_empty() {
            return Err(FederationError::Policy("bundle alias must not be empty".into()).into());
        }
        let conn = self.storage.conn().lock();
        conn.execute(
            "INSERT OR IGNORE INTO cross_links \
             (src_bundle, src_chunk, dst_bundle, dst_chunk, relation, note, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![
                src_bundle,
                src_chunk,
                dst_bundle,
                dst_chunk,
                if relation.trim().is_empty() {
                    "related"
                } else {
                    relation
                },
                note,
                crate::storage::unix_now()
            ],
        )?;
        Ok(())
    }

    /// Lists links originating at one chunk.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn from(&self, bundle: &str, chunk: i64) -> Result<Vec<CrossLink>> {
        let conn = self.storage.conn().lock();
        let mut stmt = conn.prepare(
            "SELECT id, src_bundle, src_chunk, dst_bundle, dst_chunk, relation, note \
             FROM cross_links WHERE src_bundle = ?1 AND src_chunk = ?2 ORDER BY id",
        )?;
        let rows = stmt.query_map(rusqlite::params![bundle, chunk], map_link)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Lists every link stored in this bundle.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn all(&self) -> Result<Vec<CrossLink>> {
        let conn = self.storage.conn().lock();
        let mut stmt = conn.prepare(
            "SELECT id, src_bundle, src_chunk, dst_bundle, dst_chunk, relation, note \
             FROM cross_links ORDER BY id",
        )?;
        let rows = stmt.query_map([], map_link)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }
}

fn map_link(row: &rusqlite::Row<'_>) -> rusqlite::Result<CrossLink> {
    Ok(CrossLink {
        id: row.get(0)?,
        src_bundle: row.get(1)?,
        src_chunk: row.get(2)?,
        dst_bundle: row.get(3)?,
        dst_chunk: row.get(4)?,
        relation: row.get(5)?,
        note: row.get(6)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DocKind;

    fn bundle_with(path: &Path, docs: &[&str]) -> Arc<Storage> {
        let storage = match Storage::open(path) {
            Ok(storage) => Arc::new(storage),
            Err(error) => panic!("open: {error}"),
        };
        for (index, text) in docs.iter().enumerate() {
            let chunk = crate::Chunk {
                seq: 0,
                content: (*text).to_string(),
                hierarchy_path: Vec::new(),
                heading_level: None,
                char_len: text.chars().count(),
                token_estimate: 2,
                metadata: serde_json::json!({}),
            };
            if let Err(error) =
                storage.add_document(&format!("doc-{index}.md"), DocKind::Text, text, &[chunk])
            {
                panic!("add: {error}");
            }
        }
        storage
    }

    #[test]
    fn linked_query_fuses_ranks_without_merging_data() {
        let dir = match tempfile::tempdir() {
            Ok(dir) => dir,
            Err(error) => panic!("temp: {error}"),
        };
        let main = bundle_with(&dir.path().join("main.kiv"), &["shared retrieval topic"]);
        let law = bundle_with(
            &dir.path().join("law.kiv"),
            &["shared retrieval legal topic"],
        );
        let notes = bundle_with(
            &dir.path().join("notes.kiv"),
            &["unrelated sourdough recipe"],
        );
        let federation = match LinkedBundles::from_stores(vec![
            ("main".into(), main.clone()),
            ("law".into(), law.clone()),
            ("notes".into(), notes.clone()),
        ]) {
            Ok(federation) => federation,
            Err(error) => panic!("federation: {error}"),
        };
        assert_eq!(federation.len(), 3);
        let hits = match federation.search("shared retrieval", None, 5, None, "cli") {
            Ok(hits) => hits,
            Err(error) => panic!("search: {error}"),
        };
        assert!(hits.len() >= 2);
        assert!(hits.iter().any(|hit| hit.alias == "main"));
        assert!(hits.iter().any(|hit| hit.alias == "law"));
        assert_eq!(main.stats().map(|s| s.documents).unwrap_or(0), 1);
        assert_eq!(law.stats().map(|s| s.documents).unwrap_or(0), 1);
    }

    #[test]
    fn per_bundle_policy_can_deny_federated_search() {
        let dir = match tempfile::tempdir() {
            Ok(dir) => dir,
            Err(error) => panic!("temp: {error}"),
        };
        let main = bundle_with(&dir.path().join("main.kiv"), &["allowed content"]);
        let law = bundle_with(&dir.path().join("law.kiv"), &["restricted content"]);
        let governance = Governance::new(&law);
        let policy = BundlePolicy {
            bundle_id: "law".into(),
            agents: vec![crate::governance::AgentPolicy::new(
                "cli", true, false, false,
            )],
            ..BundlePolicy::default()
        };
        if let Err(error) = governance.set_policy(policy) {
            panic!("policy: {error}");
        }
        let federation =
            match LinkedBundles::from_stores(vec![("main".into(), main), ("law".into(), law)]) {
                Ok(federation) => federation,
                Err(error) => panic!("federation: {error}"),
            };
        assert!(federation.search("content", None, 5, None, "cli").is_err());
        assert!(federation.search("content", None, 5, None, "sdk").is_ok());
    }

    #[test]
    fn cross_links_persist_and_boost_graph_results() {
        let storage = match Storage::open_in_memory() {
            Ok(storage) => storage,
            Err(error) => panic!("open: {error}"),
        };
        let links = CrossLinks::new(&storage);
        if let Err(error) = links.add("main", 1, "law", 2, "cites", "same entity") {
            panic!("add: {error}");
        }
        if let Err(error) = links.add("main", 1, "law", 2, "cites", "duplicate") {
            panic!("add duplicate: {error}");
        }
        let stored = links.all().expect("links");
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].relation, "cites");
        assert_eq!(links.from("main", 1).expect("from").len(), 1);

        let mut hits = vec![
            FederatedHit {
                alias: "main".into(),
                bundle_path: PathBuf::from("main.kiv"),
                chunk_id: 1,
                hit: crate::SearchHit {
                    chunk_id: 1,
                    document_id: 1,
                    document_path: "a.md".into(),
                    collection: "default".into(),
                    seq: 0,
                    content: "a".into(),
                    hierarchy_path: String::new(),
                    metadata: serde_json::json!({}),
                    score: 0.0,
                    source: SearchSource::Lexical,
                    page_number: None,
                    line_start: None,
                    line_end: None,
                },
                score: 0.01,
                sources: vec![SearchSource::Lexical],
            },
            FederatedHit {
                alias: "law".into(),
                bundle_path: PathBuf::from("law.kiv"),
                chunk_id: 2,
                hit: crate::SearchHit {
                    chunk_id: 2,
                    document_id: 1,
                    document_path: "b.md".into(),
                    collection: "default".into(),
                    seq: 0,
                    content: "b".into(),
                    hierarchy_path: String::new(),
                    metadata: serde_json::json!({}),
                    score: 0.0,
                    source: SearchSource::Lexical,
                    page_number: None,
                    line_start: None,
                    line_end: None,
                },
                score: 0.02,
                sources: vec![SearchSource::Lexical],
            },
        ];
        hits = apply_graph_boost(hits, &stored, 0.1);
        assert_eq!(hits[0].alias, "main");
        assert!(hits[0].sources.contains(&SearchSource::Graph));
    }
}
