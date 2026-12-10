//! Bundle path resolution for the `Kivara` brand elevation.
//!
//! `.kiv` is the primary bundle extension; `.kivra` is the legacy extension
//! used before the `.kiv` brand elevation. Bundles are SQLite databases, so the
//! bytes are identical — extension handling is purely a path concern. This
//! module centralizes that concern so the CLI, Node bindings, Python bindings
//! and Studio all accept both extensions with zero user friction.

use std::path::{Path, PathBuf};

/// Primary extension of a Kivara bundle (without the leading dot).
pub const PRIMARY_EXTENSION: &str = "kiv";

/// Legacy extension shipped by Kivara 0.1 and earlier (without the dot).
pub const LEGACY_EXTENSION: &str = "kivra";

/// Canonical product name.
pub const BRAND: &str = "Kivara";

/// Default filename for `kivara init`.
pub const DEFAULT_BUNDLE: &str = "index.kiv";

/// Whether `path` uses the legacy `.kivra` extension (case-insensitive).
#[must_use]
pub fn is_legacy_bundle(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case(LEGACY_EXTENSION))
}

/// Whether `path` uses the primary `.kiv` extension (case-insensitive).
#[must_use]
pub fn is_primary_bundle(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case(PRIMARY_EXTENSION))
}

/// Whether `path` names a Kivara bundle of either generation.
#[must_use]
pub fn is_bundle(path: &Path) -> bool {
    is_legacy_bundle(path) || is_primary_bundle(path)
}

/// Returns `path` with a `.kivra` extension rewritten to `.kiv`.
/// Paths with any other extension are returned unchanged.
#[must_use]
pub fn with_primary_extension(path: &Path) -> PathBuf {
    if is_legacy_bundle(path) {
        path.with_extension(PRIMARY_EXTENSION)
    } else {
        path.to_path_buf()
    }
}

/// The "other generation" path for a bundle: `.kiv` ↔ `.kivra`.
/// Returns `None` for paths that are not bundles.
#[must_use]
pub fn alternate_extension(path: &Path) -> Option<PathBuf> {
    let ext = path.extension()?.to_str()?;
    if ext.eq_ignore_ascii_case(LEGACY_EXTENSION) {
        Some(path.with_extension(PRIMARY_EXTENSION))
    } else if ext.eq_ignore_ascii_case(PRIMARY_EXTENSION) {
        Some(path.with_extension(LEGACY_EXTENSION))
    } else {
        None
    }
}

/// Resolves a user-supplied path to an existing bundle of either generation.
///
/// Resolution order:
/// 1. `path` itself when it already exists;
/// 2. its sibling with the other extension when that exists
///    (e.g. `knowledge.kiv` → an existing `knowledge.kivra`);
/// 3. `path` unchanged (a new `.kiv` file will be created).
///
/// This is what makes legacy bundles open with zero friction: a user who
/// upgrades Kivara and keeps typing `knowledge.kiv` still reaches their old
/// `knowledge.kivra` data.
#[must_use]
pub fn resolve_existing(path: &Path) -> PathBuf {
    if path.exists() {
        return path.to_path_buf();
    }
    if let Some(alternate) = alternate_extension(path)
        && alternate.exists()
    {
        return alternate;
    }
    path.to_path_buf()
}

/// Outcome of planning a legacy-bundle migration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MigrationPlan {
    /// The source does not exist; nothing can be migrated.
    Missing {
        /// Requested source path.
        source: PathBuf,
    },
    /// The requested path is already the current `.kiv` generation.
    AlreadyCurrent {
        /// Existing `.kiv` path.
        path: PathBuf,
    },
    /// A legacy `.kivra` bundle should be copied to `target`.
    Migrate {
        /// Existing legacy source.
        source: PathBuf,
        /// Destination `.kiv` path.
        target: PathBuf,
        /// Whether the destination already exists (must not be overwritten).
        target_exists: bool,
    },
}

/// Plans a migration from a legacy `.kivra` path to its `.kiv` successor.
///
/// Accepts both `legacy.kivra` and `legacy.kiv` as input: if the `.kiv` form
/// is supplied, the sibling `.kivra` (if present) is used as the source.
#[must_use]
pub fn plan_migration(path: &Path) -> MigrationPlan {
    if is_primary_bundle(path) {
        if path.exists() {
            return MigrationPlan::AlreadyCurrent {
                path: path.to_path_buf(),
            };
        }
        let legacy = path.with_extension(LEGACY_EXTENSION);
        if legacy.exists() {
            let target = path.to_path_buf();
            return MigrationPlan::Migrate {
                source: legacy,
                target_exists: target.exists(),
                target,
            };
        }
        return MigrationPlan::Missing {
            source: path.to_path_buf(),
        };
    }
    if is_legacy_bundle(path) {
        let target = with_primary_extension(path);
        if path.exists() {
            return MigrationPlan::Migrate {
                source: path.to_path_buf(),
                target_exists: target.exists(),
                target,
            };
        }
        if target.exists() {
            return MigrationPlan::AlreadyCurrent { path: target };
        }
    }
    MigrationPlan::Missing {
        source: path.to_path_buf(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp(name: &str) -> (tempfile::TempDir, PathBuf) {
        let dir = match tempfile::tempdir() {
            Ok(dir) => dir,
            Err(error) => panic!("tempdir: {error}"),
        };
        let bundle_path = dir.path().join(name);
        (dir, bundle_path)
    }

    #[test]
    fn extension_classification_is_case_insensitive() {
        assert!(is_primary_bundle(Path::new("a.KIV")));
        assert!(is_legacy_bundle(Path::new("a.KiVrA")));
        assert!(!is_bundle(Path::new("a.db")));
        assert!(!is_bundle(Path::new("a")));
    }

    #[test]
    fn with_primary_extension_rewrites_only_legacy() {
        assert_eq!(
            with_primary_extension(Path::new("docs/old.kivra")),
            PathBuf::from("docs/old.kiv")
        );
        assert_eq!(
            with_primary_extension(Path::new("docs/new.kiv")),
            PathBuf::from("docs/new.kiv")
        );
        assert_eq!(
            with_primary_extension(Path::new("docs/other.db")),
            PathBuf::from("docs/other.db")
        );
    }

    #[test]
    fn alternate_extension_switches_generations() {
        assert_eq!(
            alternate_extension(Path::new("x.kiv")),
            Some(PathBuf::from("x.kivra"))
        );
        assert_eq!(
            alternate_extension(Path::new("x.kivra")),
            Some(PathBuf::from("x.kiv"))
        );
        assert_eq!(alternate_extension(Path::new("x.db")), None);
    }

    #[test]
    fn resolve_existing_prefers_exact_then_sibling_legacy() {
        let (_dir, legacy) = temp("legacy.kivra");
        if let Err(error) = fs::write(&legacy, b"legacy bytes") {
            panic!("write: {error}");
        }
        let primary = legacy.with_extension(PRIMARY_EXTENSION);
        assert_eq!(resolve_existing(&primary), legacy);
        assert_eq!(resolve_existing(&legacy), legacy);
    }

    #[test]
    fn resolve_existing_keeps_new_path_when_nothing_exists() {
        let (_dir, fresh) = temp("fresh.kiv");
        assert_eq!(resolve_existing(&fresh), fresh);
    }

    #[test]
    fn resolve_existing_prefers_existing_primary_over_legacy() {
        let (_dir, primary) = temp("both.kiv");
        let legacy = primary.with_extension(LEGACY_EXTENSION);
        if let Err(error) = fs::write(&primary, b"new") {
            panic!("write: {error}");
        }
        if let Err(error) = fs::write(&legacy, b"old") {
            panic!("write: {error}");
        }
        assert_eq!(resolve_existing(&primary), primary);
        assert_eq!(resolve_existing(&legacy), legacy);
    }

    #[test]
    fn migration_plan_detects_legacy_source() {
        let (_dir, legacy) = temp("plan.kivra");
        if let Err(error) = fs::write(&legacy, b"x") {
            panic!("write: {error}");
        }
        assert_eq!(
            plan_migration(&legacy),
            MigrationPlan::Migrate {
                source: legacy.clone(),
                target: legacy.with_extension(PRIMARY_EXTENSION),
                target_exists: false,
            }
        );
        assert_eq!(
            plan_migration(&legacy.with_extension(PRIMARY_EXTENSION)),
            MigrationPlan::Migrate {
                source: legacy.clone(),
                target: legacy.with_extension(PRIMARY_EXTENSION),
                target_exists: false,
            }
        );
    }

    #[test]
    fn migration_plan_reports_missing_and_current() {
        let (_dir, fresh) = temp("nothing.kiv");
        assert_eq!(
            plan_migration(&fresh),
            MigrationPlan::Missing {
                source: fresh.clone()
            }
        );
        if let Err(error) = fs::write(&fresh, b"x") {
            panic!("write: {error}");
        }
        assert_eq!(
            plan_migration(&fresh),
            MigrationPlan::AlreadyCurrent { path: fresh }
        );
    }
}
