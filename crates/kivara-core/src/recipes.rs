//! Versioned retrieval recipes and an energy-aware search scheduler.
//!
//! A recipe captures hybrid lane weights, reranking policy, progressive
//! refinement threshold, a cost cap and search filters. Recipes live inside
//! the `.kiv` file in their own table, independent of document data, and
//! every save creates a new immutable version so rollback is a first-class
//! operation.
//!
//! [`PowerMode`] maps a recipe onto a concrete [`SearchPlan`] appropriate for
//! the device: battery uses lexical-only retrieval, balanced keeps hybrid
//! search, and performance enables graph expansion and reranking.

use rusqlite::OptionalExtension;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::search::SearchFilter;
use crate::storage::Storage;
use crate::{KivaraError, Result};

/// Current recipe payload format.
pub const RECIPE_FORMAT: u32 = 1;

/// Errors raised by recipe operations.
#[derive(Debug, Error)]
pub enum RecipeError {
    /// Recipe name or weight configuration was invalid.
    #[error("invalid retrieval recipe: {0}")]
    Invalid(String),
    /// The requested version does not exist.
    #[error("recipe `{name}` has no version {version}")]
    VersionNotFound {
        /// Recipe name.
        name: String,
        /// Missing version.
        version: u32,
    },
    /// The recipe table contains malformed JSON.
    #[error("corrupt recipe payload for `{0}`")]
    Corrupt(String),
}

/// Relative contribution of each retrieval lane before fusion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RecipeWeights {
    /// BM25 lexical lane weight.
    pub lexical: f32,
    /// Dense vector lane weight.
    pub vector: f32,
    /// Knowledge-graph expansion weight.
    pub graph: f32,
}

impl Default for RecipeWeights {
    fn default() -> Self {
        Self {
            lexical: 0.5,
            vector: 0.4,
            graph: 0.1,
        }
    }
}

impl RecipeWeights {
    /// Normalizes all weights to sum to 1.
    #[must_use]
    pub fn normalized(self) -> Self {
        let total = self.lexical + self.vector + self.graph;
        if !total.is_finite() || total <= 0.0 {
            return Self::default();
        }
        Self {
            lexical: self.lexical / total,
            vector: self.vector / total,
            graph: self.graph / total,
        }
    }

    /// `true` when every weight is finite and non-negative.
    #[must_use]
    pub fn is_valid(self) -> bool {
        [self.lexical, self.vector, self.graph]
            .iter()
            .all(|weight| weight.is_finite() && *weight >= 0.0)
            && self.lexical + self.vector + self.graph > 0.0
    }
}

/// Post-retrieval reranking strategy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RerankPolicy {
    /// Keep the fused order.
    None,
    /// Greedy MMR with the given relevance/diversity balance.
    Mmr {
        /// `lambda` in `[0, 1]`; 1 preserves relevance, 0 favors diversity.
        lambda: f32,
    },
    /// Cross-encoder (or best available local reranker).
    CrossEncoder,
}

/// A named, versioned search policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievalRecipe {
    /// Format version.
    pub format: u32,
    /// Stable recipe name.
    pub name: String,
    /// Monotonically increasing version.
    pub version: u32,
    /// Lane weights.
    pub weights: RecipeWeights,
    /// Reranking policy.
    pub rerank: RerankPolicy,
    /// Score below which progressive refinement stops.
    pub refinement_threshold: f32,
    /// Maximum estimated USD spend for a query.
    pub cost_cap_usd: f64,
    /// Filters applied to every query using this recipe.
    pub filters: SearchFilter,
    /// Human note.
    pub note: String,
    /// Creation timestamp (unix seconds).
    pub created_at: i64,
}

impl RetrievalRecipe {
    /// Creates a new recipe at version 1.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            format: RECIPE_FORMAT,
            name: name.into(),
            version: 1,
            weights: RecipeWeights::default(),
            rerank: RerankPolicy::None,
            refinement_threshold: 0.01,
            cost_cap_usd: 0.05,
            filters: SearchFilter::default(),
            note: String::new(),
            created_at: 0,
        }
    }

    /// Validates the recipe.
    ///
    /// # Errors
    /// Returns [`RecipeError::Invalid`] on a blank name or bad parameters.
    pub fn validate(&self) -> std::result::Result<(), RecipeError> {
        if self.name.trim().is_empty() {
            return Err(RecipeError::Invalid("name must not be empty".into()));
        }
        if !self.weights.is_valid() {
            return Err(RecipeError::Invalid("weights must be non-negative".into()));
        }
        if !self.refinement_threshold.is_finite() || self.refinement_threshold < 0.0 {
            return Err(RecipeError::Invalid(
                "refinement_threshold must be finite and non-negative".into(),
            ));
        }
        if !self.cost_cap_usd.is_finite() || self.cost_cap_usd < 0.0 {
            return Err(RecipeError::Invalid(
                "cost_cap_usd must be finite and non-negative".into(),
            ));
        }
        if let RerankPolicy::Mmr { lambda } = self.rerank
            && (!lambda.is_finite() || !(0.0..=1.0).contains(&lambda))
        {
            return Err(RecipeError::Invalid("MMR lambda must be in 0..=1".into()));
        }
        Ok(())
    }

    /// Builds a device-appropriate execution plan.
    #[must_use]
    pub fn plan_for(&self, mode: PowerMode) -> SearchPlan {
        mode.plan(self)
    }
}

/// Device energy budget selected with `--power-mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PowerMode {
    /// Minimize CPU and memory: lexical lane only, no reranking.
    Battery,
    /// Hybrid retrieval with lightweight MMR reranking.
    #[default]
    Balanced,
    /// Full hybrid + graph + cross-encoder reranking.
    Performance,
}

impl PowerMode {
    /// Canonical CLI name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Battery => "battery",
            Self::Balanced => "balanced",
            Self::Performance => "performance",
        }
    }

    /// Parses a mode name, defaulting to balanced for unknown values.
    #[must_use]
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "battery" | "low" | "eco" => Self::Battery,
            "performance" | "high" | "turbo" => Self::Performance,
            _ => Self::Balanced,
        }
    }

    /// Maps this mode and `recipe` onto a concrete search plan.
    #[must_use]
    pub fn plan(self, recipe: &RetrievalRecipe) -> SearchPlan {
        match self {
            Self::Battery => SearchPlan {
                lanes: vec![SearchLane::Lexical],
                rerank: RerankPolicy::None,
                graph_hops: 0,
                max_candidates: 32,
                weights: RecipeWeights {
                    lexical: 1.0,
                    vector: 0.0,
                    graph: 0.0,
                },
                cost_cap_usd: recipe.cost_cap_usd.min(0.0),
            },
            Self::Balanced => SearchPlan {
                lanes: vec![SearchLane::Lexical, SearchLane::Vector],
                rerank: RerankPolicy::Mmr { lambda: 0.8 },
                graph_hops: 1,
                max_candidates: 96,
                weights: recipe.weights.normalized(),
                cost_cap_usd: recipe.cost_cap_usd,
            },
            Self::Performance => SearchPlan {
                lanes: vec![SearchLane::Lexical, SearchLane::Vector, SearchLane::Graph],
                rerank: RerankPolicy::CrossEncoder,
                graph_hops: 3,
                max_candidates: 256,
                weights: recipe.weights.normalized(),
                cost_cap_usd: recipe.cost_cap_usd,
            },
        }
    }
}

/// Retrieval lane enabled by a plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchLane {
    /// FTS5 BM25 lane.
    Lexical,
    /// Dense vector lane.
    Vector,
    /// Knowledge-graph expansion lane.
    Graph,
}

/// Concrete, device-aware execution plan derived from a recipe.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchPlan {
    /// Lanes to execute.
    pub lanes: Vec<SearchLane>,
    /// Reranking step.
    pub rerank: RerankPolicy,
    /// Maximum graph traversal depth.
    pub graph_hops: u8,
    /// Candidate pool size.
    pub max_candidates: usize,
    /// Effective lane weights.
    pub weights: RecipeWeights,
    /// Effective USD cost ceiling.
    pub cost_cap_usd: f64,
}

impl SearchPlan {
    /// `true` when the plan needs a dense query vector.
    #[must_use]
    pub fn needs_vector(&self) -> bool {
        self.lanes.contains(&SearchLane::Vector)
    }
}

/// CRUD facade for recipes stored in one bundle.
#[derive(Debug, Clone, Copy)]
pub struct RecipeStore<'a> {
    storage: &'a Storage,
}

impl<'a> RecipeStore<'a> {
    /// Creates a store facade for `storage`.
    #[must_use]
    pub const fn new(storage: &'a Storage) -> Self {
        Self { storage }
    }

    /// Saves a new version of `recipe`, assigning the next version number.
    ///
    /// # Errors
    /// Fails on invalid recipes or SQLite errors.
    pub fn save(&self, mut recipe: RetrievalRecipe) -> Result<RetrievalRecipe> {
        recipe
            .validate()
            .map_err(|error| KivaraError::External(error.to_string()))?;
        let next = self.versions(&recipe.name)?.into_iter().max().unwrap_or(0) + 1;
        recipe.version = next;
        recipe.created_at = crate::storage::unix_now();
        let payload = serde_json::to_string(&recipe)?;
        let conn = self.storage.conn().lock();
        conn.execute(
            "INSERT INTO retrieval_recipes (name, version, payload, active, created_at, note) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            rusqlite::params![
                recipe.name,
                recipe.version as i64,
                payload,
                0,
                recipe.created_at,
                recipe.note
            ],
        )?;
        self.mark_active_unlocked(&conn, &recipe.name, recipe.version)?;
        Ok(recipe)
    }

    /// Loads one version of a recipe.
    ///
    /// # Errors
    /// Fails when the version does not exist or its payload is corrupt.
    pub fn version(&self, name: &str, version: u32) -> Result<RetrievalRecipe> {
        let conn = self.storage.conn().lock();
        let payload: Option<String> = conn
            .query_row(
                "SELECT payload FROM retrieval_recipes WHERE name = ?1 AND version = ?2",
                rusqlite::params![name, version as i64],
                |row| row.get(0),
            )
            .optional()?;
        drop(conn);
        let payload = payload.ok_or_else(|| {
            KivaraError::External(
                RecipeError::VersionNotFound {
                    name: name.to_string(),
                    version,
                }
                .to_string(),
            )
        })?;
        serde_json::from_str(&payload).map_err(|error| {
            KivaraError::External(RecipeError::Corrupt(error.to_string()).to_string())
        })
    }

    /// Returns the active (most recently saved) recipe.
    ///
    /// # Errors
    /// Fails when `name` has no versions.
    pub fn active(&self, name: &str) -> Result<RetrievalRecipe> {
        let conn = self.storage.conn().lock();
        let result: Option<(i64, String)> = conn
            .query_row(
                "SELECT version, payload FROM retrieval_recipes WHERE name = ?1 AND active = 1",
                [name],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        drop(conn);
        match result {
            Some((_, payload)) => serde_json::from_str(&payload).map_err(|error| {
                KivaraError::External(RecipeError::Corrupt(error.to_string()).to_string())
            }),
            None => {
                let versions = self.versions(name)?;
                let latest = versions.into_iter().max().ok_or_else(|| {
                    KivaraError::External(
                        RecipeError::VersionNotFound {
                            name: name.to_string(),
                            version: 0,
                        }
                        .to_string(),
                    )
                })?;
                self.version(name, latest)
            }
        }
    }

    /// Lists every saved version of `name` in ascending order.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn versions(&self, name: &str) -> Result<Vec<u32>> {
        let conn = self.storage.conn().lock();
        let mut stmt = conn.prepare(
            "SELECT version FROM retrieval_recipes WHERE name = ?1 ORDER BY version ASC",
        )?;
        let rows = stmt.query_map([name], |row| row.get::<_, i64>(0))?;
        let mut versions = Vec::new();
        for row in rows {
            versions.push(u32::try_from(row?).unwrap_or(0));
        }
        Ok(versions)
    }

    /// Rolls `name` back by saving version `version` as a new active version.
    ///
    /// # Errors
    /// Fails when the target version does not exist.
    pub fn rollback(&self, name: &str, version: u32) -> Result<RetrievalRecipe> {
        let mut recipe = self.version(name, version)?;
        recipe.note = format!("rollback to v{version}");
        self.save(recipe)
    }

    fn mark_active_unlocked(
        &self,
        conn: &rusqlite::Connection,
        name: &str,
        version: u32,
    ) -> Result<()> {
        conn.execute(
            "UPDATE retrieval_recipes SET active = 0 WHERE name = ?1",
            [name],
        )?;
        conn.execute(
            "UPDATE retrieval_recipes SET active = 1 WHERE name = ?1 AND version = ?2",
            rusqlite::params![name, version as i64],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> Storage {
        match Storage::open_in_memory() {
            Ok(storage) => storage,
            Err(error) => panic!("open: {error}"),
        }
    }

    #[test]
    fn power_modes_select_progressively_heavier_plans() {
        let mut recipe = RetrievalRecipe::new("default");
        recipe.weights = RecipeWeights {
            lexical: 2.0,
            vector: 3.0,
            graph: 5.0,
        };
        let battery = recipe.plan_for(PowerMode::Battery);
        assert_eq!(battery.lanes, vec![SearchLane::Lexical]);
        assert!(!battery.needs_vector());
        assert_eq!(battery.graph_hops, 0);
        let balanced = recipe.plan_for(PowerMode::Balanced);
        assert_eq!(balanced.weights.lexical, 0.2);
        assert_eq!(balanced.graph_hops, 1);
        let fast = recipe.plan_for(PowerMode::Performance);
        assert_eq!(fast.graph_hops, 3);
        assert_eq!(fast.rerank, RerankPolicy::CrossEncoder);
        assert!(fast.max_candidates > balanced.max_candidates);
        assert_eq!(PowerMode::parse("eco"), PowerMode::Battery);
        assert_eq!(PowerMode::parse("nonsense"), PowerMode::Balanced);
    }

    #[test]
    fn recipes_are_versioned_and_rollback_creates_a_new_version() {
        let storage = store();
        let recipes = RecipeStore::new(&storage);
        let mut first = RetrievalRecipe::new("hybrid");
        first.note = "initial".into();
        let saved = match recipes.save(first) {
            Ok(saved) => saved,
            Err(error) => panic!("save: {error}"),
        };
        assert_eq!(saved.version, 1);
        let mut second = saved.clone();
        second.weights = RecipeWeights {
            lexical: 0.8,
            vector: 0.2,
            graph: 0.0,
        };
        if let Err(error) = recipes.save(second) {
            panic!("save v2: {error}");
        }
        assert_eq!(recipes.versions("hybrid").expect("versions"), vec![1, 2]);
        let rolled = match recipes.rollback("hybrid", 1) {
            Ok(recipe) => recipe,
            Err(error) => panic!("rollback: {error}"),
        };
        assert_eq!(rolled.version, 3);
        assert_eq!(rolled.weights, RecipeWeights::default());
        assert_eq!(recipes.active("hybrid").expect("active").version, 3);
        assert!(recipes.version("hybrid", 99).is_err());
    }

    #[test]
    fn invalid_recipes_are_rejected() {
        let storage = store();
        let recipes = RecipeStore::new(&storage);
        let mut recipe = RetrievalRecipe::new("bad");
        recipe.weights = RecipeWeights {
            lexical: -1.0,
            vector: 0.0,
            graph: 0.0,
        };
        assert!(recipes.save(recipe).is_err());
    }
}
