//! Phase 10 CLI services: attestation, traveling policies, recipes, mesh and
//! federated/time-travel query helpers.

use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use kivara_core::governance::{BundlePolicy, Governance, GovernanceError, KeyPair};
use kivara_core::recipes::{PowerMode, RecipeStore, RetrievalRecipe};
use kivara_core::storage::Storage;

use crate::phase9_cmd;

/// Generates an Ed25519 keypair and prints the public key.
pub(crate) fn keygen(output: &Path) -> Result<()> {
    let key = KeyPair::generate().context("generate Ed25519 keypair")?;
    key.write(output)
        .with_context(|| format!("write key to {} (keep this file private)", output.display()))?;
    println!("key: {}", output.display());
    println!("public: {}", key.public_hex);
    Ok(())
}

/// Signs the canonical bundle manifest with a private key.
pub(crate) fn sign(path: &Path, key_path: &Path, password: Option<&str>) -> Result<()> {
    let key = KeyPair::read(key_path).with_context(|| format!("read {}", key_path.display()))?;
    phase9_cmd::with_bundle(path, password, false, |storage| {
        let manifest = Governance::new(storage)
            .sign(&key)
            .context("sign bundle manifest")?;
        println!("signed: {}", path.display());
        println!(
            "manifest: v{} · {} documents · {} chunks · policy {}",
            manifest.schema_version,
            manifest.documents.len(),
            manifest.chunk_count,
            manifest.policy.bundle_id
        );
        println!("public: {}", key.public_hex);
        Ok(())
    })
}

/// Verifies a bundle attestation against its current content.
pub(crate) fn verify(path: &Path, password: Option<&str>) -> Result<()> {
    phase9_cmd::with_bundle(path, password, false, |storage| {
        match Governance::new(storage).verify() {
            Ok(report) => {
                println!("verified: {}", path.display());
                println!(
                    "signer: {} · documents {} · chunks {} · schema v{}",
                    report.signer, report.documents, report.chunks, report.schema_version
                );
                Ok(())
            }
            Err(GovernanceError::NotSigned) => bail!("bundle is not signed"),
            Err(error) => bail!("verification failed: {error}"),
        }
    })
}

/// Prints the traveling policy embedded in a bundle.
pub(crate) fn policy_show(path: &Path, password: Option<&str>) -> Result<()> {
    phase9_cmd::with_bundle(path, password, false, |storage| {
        let policy = Governance::new(storage).policy()?;
        println!("{}", serde_json::to_string_pretty(&policy)?);
        Ok(())
    })
}

/// Replaces the traveling policy from a JSON document.
pub(crate) fn policy_set(path: &Path, json: &str, password: Option<&str>) -> Result<()> {
    let policy: BundlePolicy =
        serde_json::from_str(json).context("policy must be a JSON BundlePolicy object")?;
    phase9_cmd::with_bundle(path, password, false, |storage| {
        Governance::new(storage).set_policy(policy)?;
        println!("policy updated: {}", path.display());
        Ok(())
    })
}

/// Saves a retrieval recipe from inline JSON, creating a new version.
pub(crate) fn recipe_save(path: &Path, name: &str, json: &str) -> Result<()> {
    let storage = Storage::open(path)?;
    let mut recipe: RetrievalRecipe =
        serde_json::from_str(json).context("recipe must be a JSON RetrievalRecipe object")?;
    recipe.name = name.to_string();
    let saved = RecipeStore::new(&storage).save(recipe)?;
    println!("recipe: {name} v{}", saved.version);
    Ok(())
}

/// Lists all saved versions of a recipe and marks the active one.
pub(crate) fn recipe_list(path: &Path, name: &str) -> Result<()> {
    let storage = Storage::open(path)?;
    let store = RecipeStore::new(&storage);
    let active = store.active(name)?;
    for version in store.versions(name)? {
        let marker = if version == active.version { "*" } else { " " };
        println!("{marker} v{version}");
    }
    Ok(())
}

/// Rolls a recipe back by saving the target version as a new active version.
pub(crate) fn recipe_rollback(path: &Path, name: &str, version: u32) -> Result<()> {
    let storage = Storage::open(path)?;
    let rolled = RecipeStore::new(&storage).rollback(name, version)?;
    println!("rolled back: {name} → v{}", rolled.version);
    Ok(())
}

/// Serves authenticated bundles on the LAN until interrupted.
pub(crate) fn mesh_serve(path: &Path, port: u16, key_path: &Path) -> Result<()> {
    let key = KeyPair::read(key_path).context("read signing key")?;
    let name = path
        .file_name()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_else(|| "bundle.kiv".to_string());
    let shared = vec![(name, path.to_path_buf())];
    let listener = TcpListener::bind(SocketAddr::from(([0, 0, 0, 0], port)))
        .with_context(|| format!("bind mesh port {port}"))?;
    println!("mesh listening on 0.0.0.0:{port} (bundle: {})", shared[0].0);
    loop {
        kivara_core::mesh::serve_once(&listener, "kivara-node", &shared, &key.signing)
            .context("serve mesh request")?;
    }
}

/// Fetches an authenticated bundle from a LAN peer.
pub(crate) fn mesh_fetch(
    peer: SocketAddr,
    name: &str,
    key_path: Option<&Path>,
    output: &Path,
) -> Result<()> {
    let trusted = match key_path {
        Some(path) => {
            let key = KeyPair::read(path).context("read trusted key")?;
            Some(
                kivara_core::mesh::parse_public_key(&key.public_hex)
                    .context("parse trusted public key")?,
            )
        }
        None => None,
    };
    let (verifier, bytes) = kivara_core::mesh::fetch_bundle(
        peer,
        name,
        trusted.as_ref(),
        output,
        Duration::from_secs(3),
    )
    .context("fetch bundle from peer")?;
    println!(
        "received: {} ({} bytes, signer {})",
        output.display(),
        bytes,
        kivara_core::governance::to_hex(&verifier.to_bytes())
    );
    Ok(())
}

/// Opens the query federation and returns each bundle's store.
#[allow(clippy::type_complexity)]
pub(crate) fn open_federation(
    primary: &Path,
    links: &[PathBuf],
) -> Result<(Arc<Storage>, Vec<Arc<Storage>>)> {
    let mut paths = vec![primary.to_path_buf()];
    paths.extend(links.iter().cloned());
    let mut opened = Vec::with_capacity(paths.len());
    for path in paths {
        opened.push(Arc::new(
            Storage::open(&path).with_context(|| format!("open {}", path.display()))?,
        ));
    }
    let primary_store = match opened.first() {
        Some(store) => Arc::clone(store),
        None => bail!("no bundles supplied"),
    };
    Ok((primary_store, opened.into_iter().skip(1).collect()))
}

/// Prints historical hits from a named snapshot without touching live data.
pub(crate) fn as_of_query(storage: &Storage, name: &str, query: &str, top_k: usize) -> Result<()> {
    let hits = storage.search_as_of(name, query, top_k)?;
    println!("as-of: {name} ({})", hits.len());
    for (rank, hit) in hits.iter().enumerate() {
        println!(
            "#{} [{}] score={:.4} {}",
            rank + 1,
            hit.source.as_str(),
            hit.score,
            kivara_core::format_citation(rank + 1, hit)
        );
        println!("   {}", crate::preview(&hit.content, 160));
    }
    Ok(())
}

/// Executes a query across the primary bundle and every `--link` bundle.
pub(crate) fn federated_query(
    primary: &Path,
    links: &[PathBuf],
    query: &str,
    vector: Option<&[f32]>,
    filter: Option<&kivara_core::SearchFilter>,
    top_k: usize,
    agent: &str,
) -> Result<()> {
    let (main_store, linked) = open_federation(primary, links)?;
    let mut entries = vec![("primary".to_string(), main_store)];
    for (index, storage) in linked.into_iter().enumerate() {
        let alias = links
            .get(index)
            .and_then(|path| path.file_stem())
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_else(|| format!("link-{}", index + 1));
        entries.push((alias, storage));
    }
    let federation = kivara_core::LinkedBundles::from_stores(entries)
        .context("open linked bundle federation")?;
    let hits = federation.search(query, vector, top_k, filter, agent)?;
    println!(
        "federated: {} bundle(s), {} hit(s)",
        federation.len(),
        hits.len()
    );
    for (rank, hit) in hits.iter().enumerate() {
        println!(
            "#{} [{}] {} score={:.4} {}",
            rank + 1,
            hit.alias,
            hit.sources
                .iter()
                .map(|source| source.as_str())
                .collect::<Vec<_>>()
                .join("+"),
            hit.score,
            kivara_core::format_citation(rank + 1, &hit.hit)
        );
        println!("   {}", crate::preview(&hit.hit.content, 160));
    }
    Ok(())
}

/// Resolves a power mode from the CLI flag.
#[must_use]
pub(crate) fn power_mode(value: Option<&str>) -> PowerMode {
    value.map_or(PowerMode::Balanced, PowerMode::parse)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_mode_falls_back_to_balanced() {
        assert_eq!(power_mode(None), PowerMode::Balanced);
        assert_eq!(power_mode(Some("battery")), PowerMode::Battery);
        assert_eq!(power_mode(Some("?")), PowerMode::Balanced);
    }
}
