//! Sovereign bundle governance: Ed25519 attestation and traveling policies.
//!
//! A `.kiv` bundle can carry a signed manifest that binds its document set,
//! chunk count, schema version and [`BundlePolicy`] to a signing key. The
//! signature is stored in the bundle's `meta` table, so verification never
//! needs an external sidecar file.
//!
//! Policies travel with the bundle and are enforced at every access surface
//! (CLI query/ask/MCP and SDKs): external API use, export, and per-agent
//! read/search/write rights. Key material is held in
//! [`zeroize::Zeroizing`] buffers and wiped on drop. No `unsafe` is used.

use std::collections::BTreeSet;
use std::path::Path;

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use rusqlite::OptionalExtension;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use zeroize::Zeroizing;

use crate::storage::Storage;
use crate::{KivaraError, Result};

/// Current attestation manifest format.
///
/// Version 2 binds a streaming digest of every chunk's content and provenance
/// fields, closing the gap where document hashes alone could not detect edits
/// made directly to the `chunks` table.
pub const MANIFEST_FORMAT: u32 = 2;
/// `meta` key holding the canonical JSON [`BundlePolicy`].
pub const POLICY_KEY: &str = "governance_policy";
/// `meta` key holding the hex-encoded Ed25519 public key.
pub const PUBLIC_KEY_KEY: &str = "governance_public_key";
/// `meta` key holding the hex-encoded signature over the canonical manifest.
pub const SIGNATURE_KEY: &str = "governance_signature";
/// Length of an Ed25519 secret key in bytes.
pub const KEY_BYTES: usize = 32;
/// Length of an Ed25519 signature in bytes.
pub const SIGNATURE_BYTES: usize = 64;

/// Errors raised by governance operations.
#[derive(Debug, Error)]
pub enum GovernanceError {
    /// A policy forbade the requested operation.
    #[error("policy denied {action} for agent `{agent}`: {reason}")]
    PolicyDenied {
        /// Requested action.
        action: &'static str,
        /// Agent identifier.
        agent: String,
        /// Human-readable reason.
        reason: String,
    },
    /// The policy itself is inconsistent.
    #[error("invalid bundle policy: {0}")]
    InvalidPolicy(String),
    /// Key or signature bytes were malformed.
    #[error("invalid governance key material: {0}")]
    InvalidKey(String),
    /// The bundle carries no attestation.
    #[error("bundle is not signed")]
    NotSigned,
    /// Signature verification failed (tampering or wrong key).
    #[error("bundle attestation failed: signature does not match the current manifest")]
    AttestationFailed,
    /// Filesystem I/O failed.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// Bundle metadata could not be read.
    #[error("bundle metadata error: {0}")]
    Sql(#[from] rusqlite::Error),
}

/// Action an agent may attempt against a bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentAction {
    /// Read stored chunks directly.
    Read,
    /// Run lexical/vector/hybrid search.
    Search,
    /// Mutate documents, chunks or settings.
    Write,
    /// Export bundle contents.
    Export,
    /// Call a remote LLM or embedding provider.
    ExternalApi,
}

impl AgentAction {
    /// Stable name used in audit messages.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Search => "search",
            Self::Write => "write",
            Self::Export => "export",
            Self::ExternalApi => "external_api",
        }
    }
}

/// Fine-grained rights of one named agent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentPolicy {
    /// Agent identifier (`cli`, `mcp`, `sdk`, ...).
    pub agent_id: String,
    /// May read chunk contents.
    pub read: bool,
    /// May execute searches.
    pub search: bool,
    /// May write to the bundle.
    pub write: bool,
}

impl AgentPolicy {
    /// Builds a policy for `agent_id`.
    #[must_use]
    pub fn new(agent_id: impl Into<String>, read: bool, search: bool, write: bool) -> Self {
        Self {
            agent_id: agent_id.into(),
            read,
            search,
            write,
        }
    }

    /// Least-privilege default: read/search allowed, writes denied.
    #[must_use]
    pub fn default_for(agent_id: &str) -> Self {
        Self::new(agent_id, true, true, false)
    }
}

/// Privacy and safety rules embedded in the bundle manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundlePolicy {
    /// Policy format version.
    pub version: u32,
    /// Bundle id used in attestation manifests.
    pub bundle_id: String,
    /// Permit remote LLM/embedding calls (`false` = strict offline).
    pub allow_external_apis: bool,
    /// Permit exporting bundle contents.
    pub allow_export: bool,
    /// Topic substrings that must never be answered from this bundle.
    pub prohibited_topics: Vec<String>,
    /// Languages allowed in prompts (`empty` = all).
    pub allowed_languages: Vec<String>,
    /// Hints injected into grounded prompts for fact checking.
    pub fact_check_hints: Vec<String>,
    /// Per-agent rights; unlisted agents get [`AgentPolicy::default_for`].
    pub agents: Vec<AgentPolicy>,
}

impl Default for BundlePolicy {
    fn default() -> Self {
        Self {
            version: 1,
            bundle_id: String::new(),
            allow_external_apis: true,
            allow_export: true,
            prohibited_topics: Vec::new(),
            allowed_languages: Vec::new(),
            fact_check_hints: Vec::new(),
            agents: Vec::new(),
        }
    }
}

impl BundlePolicy {
    /// Validates identifiers and removes empty guardrail strings.
    ///
    /// # Errors
    /// Fails on duplicate agent ids or a blank bundle id.
    pub fn validated(mut self) -> std::result::Result<Self, GovernanceError> {
        if self.bundle_id.trim().is_empty() {
            return Err(GovernanceError::InvalidPolicy(
                "bundle_id must not be empty".into(),
            ));
        }
        let mut seen = BTreeSet::new();
        for agent in &self.agents {
            if agent.agent_id.trim().is_empty() {
                return Err(GovernanceError::InvalidPolicy(
                    "agent id must not be empty".into(),
                ));
            }
            if !seen.insert(agent.agent_id.clone()) {
                return Err(GovernanceError::InvalidPolicy(format!(
                    "duplicate agent id: {}",
                    agent.agent_id
                )));
            }
        }
        self.prohibited_topics
            .retain(|topic| !topic.trim().is_empty());
        self.allowed_languages
            .retain(|lang| !lang.trim().is_empty());
        self.fact_check_hints.retain(|hint| !hint.trim().is_empty());
        Ok(self)
    }

    /// Returns the effective rights of `agent_id`.
    #[must_use]
    pub fn agent(&self, agent_id: &str) -> AgentPolicy {
        self.agents
            .iter()
            .find(|agent| agent.agent_id == agent_id)
            .cloned()
            .unwrap_or_else(|| AgentPolicy::default_for(agent_id))
    }

    /// Authorizes one action, optionally checking a query against guardrails.
    ///
    /// # Errors
    /// Returns [`GovernanceError::PolicyDenied`] when a rule forbids it.
    pub fn authorize(
        &self,
        agent_id: &str,
        action: AgentAction,
        query: Option<&str>,
    ) -> std::result::Result<(), GovernanceError> {
        let deny = |reason: String| GovernanceError::PolicyDenied {
            action: action.as_str(),
            agent: agent_id.to_string(),
            reason,
        };
        match action {
            AgentAction::Read | AgentAction::Search => {
                let agent = self.agent(agent_id);
                let allowed = match action {
                    AgentAction::Read => agent.read,
                    _ => agent.search,
                };
                if !allowed {
                    return Err(deny("agent lacks this right".into()));
                }
            }
            AgentAction::Write => {
                if !self.agent(agent_id).write {
                    return Err(deny("agent lacks write right".into()));
                }
            }
            AgentAction::Export => {
                if !self.allow_export {
                    return Err(deny("bundle export is disabled".into()));
                }
            }
            AgentAction::ExternalApi => {
                if !self.allow_external_apis {
                    return Err(deny("strict offline policy blocks remote calls".into()));
                }
            }
        }
        if let Some(query) = query {
            let lowered = query.to_ascii_lowercase();
            for topic in &self.prohibited_topics {
                if lowered.contains(&topic.to_ascii_lowercase()) {
                    return Err(deny(format!("prohibited topic: {topic}")));
                }
            }
            if !self.allowed_languages.is_empty() {
                let detected = detect_query_language(query);
                if !self
                    .allowed_languages
                    .iter()
                    .any(|language| language.eq_ignore_ascii_case(detected))
                {
                    return Err(deny(format!("language `{detected}` is not allowed")));
                }
            }
        }
        Ok(())
    }
}

/// Lightweight script heuristic for policy checks; no model or network.
#[must_use]
pub fn detect_query_language(text: &str) -> &'static str {
    if text
        .chars()
        .any(|ch| ('\u{1200}'..='\u{137F}').contains(&ch))
    {
        "amharic"
    } else if text
        .chars()
        .any(|ch| ('\u{4E00}'..='\u{9FFF}').contains(&ch))
    {
        "chinese"
    } else {
        "english"
    }
}

/// One document entry in a canonical attestation manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestDocument {
    /// Document path.
    pub path: String,
    /// Content hash persisted at ingestion.
    pub blake3_hash: String,
}

/// Canonical, deterministic manifest bound by the Ed25519 signature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleManifest {
    /// Manifest format version.
    pub format: u32,
    /// Schema version of the bundle at signing time.
    pub schema_version: u32,
    /// Sorted document path/hash pairs.
    pub documents: Vec<ManifestDocument>,
    /// Number of chunks at signing time.
    pub chunk_count: usize,
    /// BLAKE3 digest over ordered chunk content and provenance fields.
    #[serde(default)]
    pub chunks_digest: String,
    /// Policy embedded in the signed bundle.
    pub policy: BundlePolicy,
}

/// Result of a successful verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationReport {
    /// Hex-encoded signer public key.
    pub signer: String,
    /// Documents covered by the signature.
    pub documents: usize,
    /// Chunks covered by the signature.
    pub chunks: usize,
    /// Schema version covered by the signature.
    pub schema_version: u32,
}

/// A freshly generated keypair. The secret is a zeroizing buffer.
#[derive(Debug)]
pub struct KeyPair {
    /// Ed25519 signing key.
    pub signing: SigningKey,
    /// Hex-encoded public key for distribution.
    pub public_hex: String,
}

impl KeyPair {
    /// Generates a keypair from system randomness.
    ///
    /// # Errors
    /// Fails when the platform RNG is unavailable.
    pub fn generate() -> std::result::Result<Self, GovernanceError> {
        let mut bytes = Zeroizing::new([0u8; KEY_BYTES]);
        getrandom::fill(&mut bytes[..]).map_err(|error| {
            GovernanceError::InvalidKey(format!("random source unavailable: {error}"))
        })?;
        let signing = SigningKey::from_bytes(&bytes);
        let public_hex = to_hex(&signing.verifying_key().to_bytes());
        Ok(Self {
            signing,
            public_hex,
        })
    }

    /// Reads a secret key from a JSON file written by [`KeyPair::write`].
    ///
    /// # Errors
    /// Fails on missing/malformed files or an invalid key length.
    pub fn read(path: &Path) -> std::result::Result<Self, GovernanceError> {
        let text = std::fs::read_to_string(path)?;
        let stored: StoredKey = serde_json::from_str(&text)
            .map_err(|error| GovernanceError::InvalidKey(error.to_string()))?;
        let bytes = decode_hex(&stored.secret_key)?;
        let array: [u8; KEY_BYTES] = bytes
            .as_slice()
            .try_into()
            .map_err(|_| GovernanceError::InvalidKey("secret key must be 32 bytes".into()))?;
        let signing = SigningKey::from_bytes(&array);
        let public_hex = to_hex(&signing.verifying_key().to_bytes());
        Ok(Self {
            signing,
            public_hex,
        })
    }

    /// Writes the keypair as restrictive JSON (`0600` on Unix).
    ///
    /// # Errors
    /// Fails on I/O or JSON errors.
    pub fn write(&self, path: &Path) -> std::result::Result<(), GovernanceError> {
        let stored = StoredKey {
            format: MANIFEST_FORMAT,
            public_key: self.public_hex.clone(),
            secret_key: to_hex(&self.signing.to_bytes()),
        };
        let json = serde_json::to_string_pretty(&stored)
            .map_err(|error| GovernanceError::InvalidKey(error.to_string()))?;
        write_private_file(path, json.as_bytes())?;
        Ok(())
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredKey {
    format: u32,
    public_key: String,
    secret_key: String,
}

/// Governance facade over one bundle.
#[derive(Debug, Clone, Copy)]
pub struct Governance<'a> {
    storage: &'a Storage,
}

impl<'a> Governance<'a> {
    /// Creates a facade for `storage`.
    #[must_use]
    pub const fn new(storage: &'a Storage) -> Self {
        Self { storage }
    }

    /// Reads the embedded policy, returning [`BundlePolicy::default`] when
    /// none was set.
    ///
    /// # Errors
    /// Fails on SQLite errors or a malformed policy blob.
    pub fn policy(&self) -> Result<BundlePolicy> {
        let conn = self.storage.conn().lock();
        let text = get_meta(&conn, POLICY_KEY)?;
        drop(conn);
        match text {
            Some(text) => serde_json::from_str(&text).map_err(|error| {
                KivaraError::Storage(crate::error::StorageError::InvalidBundleState(format!(
                    "malformed bundle policy: {error}"
                )))
            }),
            None => Ok(BundlePolicy::default()),
        }
    }

    /// Persists a validated policy into the bundle.
    ///
    /// # Errors
    /// Fails on invalid policies or SQLite errors.
    pub fn set_policy(&self, policy: BundlePolicy) -> Result<()> {
        let validated = policy
            .validated()
            .map_err(|error| KivaraError::External(error.to_string()))?;
        let json = serde_json::to_string(&validated)?;
        let conn = self.storage.conn().lock();
        set_meta(&conn, POLICY_KEY, &json)?;
        Ok(())
    }

    /// Builds the canonical manifest from the current bundle state.
    ///
    /// # Errors
    /// Fails on SQLite errors.
    pub fn manifest(&self) -> Result<BundleManifest> {
        let policy = self.policy()?;
        let conn = self.storage.conn().lock();
        let mut stmt = conn.prepare(
            "SELECT path, blake3_hash FROM documents ORDER BY path ASC, blake3_hash ASC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(ManifestDocument {
                path: row.get(0)?,
                blake3_hash: row.get(1)?,
            })
        })?;
        let mut documents = Vec::new();
        for row in rows {
            documents.push(row?);
        }
        drop(stmt);
        let chunk_count: i64 =
            conn.query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get(0))?;
        let chunks_digest = {
            let mut hasher = blake3::Hasher::new();
            let mut stmt = conn.prepare(
                "SELECT d.collection, d.path, c.seq, c.content, \
                        COALESCE(c.hierarchy_path, ''), COALESCE(c.heading_level, -1), \
                        COALESCE(c.metadata, '{}'), COALESCE(c.visibility, 'private'), \
                        COALESCE(c.trust_level, 'trusted_local'), COALESCE(c.provenance, ''), \
                        COALESCE(c.page_number, -1), COALESCE(c.line_start, -1), \
                        COALESCE(c.line_end, -1) \
                 FROM chunks c JOIN documents d ON d.id = c.document_id \
                 ORDER BY d.collection, d.path, c.seq, c.id",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, String>(4)?,
                    row.get::<_, i64>(5)?,
                    row.get::<_, String>(6)?,
                    row.get::<_, String>(7)?,
                    row.get::<_, String>(8)?,
                    row.get::<_, String>(9)?,
                    row.get::<_, i64>(10)?,
                    row.get::<_, i64>(11)?,
                    row.get::<_, i64>(12)?,
                ))
            })?;
            for row in rows {
                let (
                    collection,
                    path,
                    seq,
                    content,
                    hierarchy,
                    heading,
                    metadata,
                    visibility,
                    trust,
                    provenance,
                    page,
                    line_start,
                    line_end,
                ) = row?;
                hash_field(&mut hasher, &collection);
                hash_field(&mut hasher, &path);
                hasher.update(&seq.to_le_bytes());
                hash_field(&mut hasher, &content);
                hash_field(&mut hasher, &hierarchy);
                hasher.update(&heading.to_le_bytes());
                hash_field(&mut hasher, &metadata);
                hash_field(&mut hasher, &visibility);
                hash_field(&mut hasher, &trust);
                hash_field(&mut hasher, &provenance);
                hasher.update(&page.to_le_bytes());
                hasher.update(&line_start.to_le_bytes());
                hasher.update(&line_end.to_le_bytes());
            }
            hasher.finalize().to_hex().to_string()
        };
        let schema_version: String = conn
            .query_row(
                "SELECT value FROM meta WHERE key = 'schema_version'",
                [],
                |row| row.get(0),
            )
            .unwrap_or_default();
        drop(conn);
        Ok(BundleManifest {
            format: MANIFEST_FORMAT,
            schema_version: schema_version.parse().unwrap_or(0),
            documents,
            chunk_count: chunk_count as usize,
            chunks_digest,
            policy,
        })
    }

    /// Signs the current canonical manifest and stores the attestation.
    ///
    /// # Errors
    /// Fails on SQLite errors or JSON serialization failure.
    pub fn sign(&self, key: &KeyPair) -> Result<BundleManifest> {
        let manifest = self.manifest()?;
        let bytes = serde_json::to_vec(&manifest)?;
        let signature = key.signing.sign(&bytes);
        let conn = self.storage.conn().lock();
        set_meta(&conn, PUBLIC_KEY_KEY, &key.public_hex)?;
        set_meta(&conn, SIGNATURE_KEY, &to_hex(&signature.to_bytes()))?;
        drop(conn);
        Ok(manifest)
    }

    /// Verifies the stored attestation against the current bundle state.
    ///
    /// # Errors
    /// Returns [`GovernanceError::NotSigned`] when no attestation exists and
    /// [`GovernanceError::AttestationFailed`] on any mismatch.
    pub fn verify(&self) -> std::result::Result<VerificationReport, GovernanceError> {
        let conn = self.storage.conn().lock();
        let public = get_meta(&conn, PUBLIC_KEY_KEY)?;
        let signature = get_meta(&conn, SIGNATURE_KEY)?;
        drop(conn);
        let (Some(public), Some(signature)) = (public, signature) else {
            return Err(GovernanceError::NotSigned);
        };
        let public_bytes = decode_hex(&public)?;
        let public_array: [u8; KEY_BYTES] = public_bytes
            .as_slice()
            .try_into()
            .map_err(|_| GovernanceError::InvalidKey("public key must be 32 bytes".into()))?;
        let verifying = VerifyingKey::from_bytes(&public_array)
            .map_err(|error| GovernanceError::InvalidKey(error.to_string()))?;
        let signature_bytes = decode_hex(&signature)?;
        let signature_array: [u8; SIGNATURE_BYTES] = signature_bytes
            .as_slice()
            .try_into()
            .map_err(|_| GovernanceError::InvalidKey("signature must be 64 bytes".into()))?;
        let parsed = Signature::from_bytes(&signature_array);
        let manifest = self.manifest().map_err(|error| {
            GovernanceError::InvalidKey(format!("cannot rebuild manifest: {error}"))
        })?;
        let bytes = serde_json::to_vec(&manifest)
            .map_err(|error| GovernanceError::InvalidKey(error.to_string()))?;
        verifying
            .verify(&bytes, &parsed)
            .map_err(|_| GovernanceError::AttestationFailed)?;
        Ok(VerificationReport {
            signer: public,
            documents: manifest.documents.len(),
            chunks: manifest.chunk_count,
            schema_version: manifest.schema_version,
        })
    }

    /// Enforces the traveling policy for one agent action.
    ///
    /// # Errors
    /// Fails when the policy forbids the action or the query.
    pub fn enforce(
        &self,
        agent_id: &str,
        action: AgentAction,
        query: Option<&str>,
    ) -> std::result::Result<(), GovernanceError> {
        self.policy()
            .map_err(|error| GovernanceError::InvalidPolicy(error.to_string()))?
            .authorize(agent_id, action, query)
    }
}

fn hash_field(hasher: &mut blake3::Hasher, value: &str) {
    hasher.update(&(value.len() as u64).to_le_bytes());
    hasher.update(value.as_bytes());
}

fn get_meta(
    conn: &rusqlite::Connection,
    key: &str,
) -> std::result::Result<Option<String>, rusqlite::Error> {
    conn.query_row("SELECT value FROM meta WHERE key = ?1", [key], |row| {
        row.get(0)
    })
    .optional()
}

fn set_meta(
    conn: &rusqlite::Connection,
    key: &str,
    value: &str,
) -> std::result::Result<(), rusqlite::Error> {
    conn.execute(
        "INSERT INTO meta (key, value) VALUES (?1, ?2) \
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        rusqlite::params![key, value],
    )?;
    Ok(())
}

/// Hex-encodes bytes using lowercase digits.
#[must_use]
pub fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Decodes a lowercase or uppercase hex string.
///
/// # Errors
/// Fails on odd-length input or non-hex characters.
pub fn decode_hex(text: &str) -> std::result::Result<Vec<u8>, GovernanceError> {
    if !text.len().is_multiple_of(2) {
        return Err(GovernanceError::InvalidKey("odd-length hex string".into()));
    }
    let mut out = Vec::with_capacity(text.len() / 2);
    for &[high_byte, low_byte] in text.as_bytes().as_chunks::<2>().0 {
        let high = (high_byte as char).to_digit(16).ok_or_else(|| {
            GovernanceError::InvalidKey(format!("invalid hex character: {}", high_byte as char))
        })?;
        let low = (low_byte as char).to_digit(16).ok_or_else(|| {
            GovernanceError::InvalidKey(format!("invalid hex character: {}", low_byte as char))
        })?;
        out.push((high * 16 + low) as u8);
    }
    Ok(out)
}

#[cfg(not(windows))]
fn write_private_file(path: &Path, bytes: &[u8]) -> std::result::Result<(), GovernanceError> {
    use std::os::unix::fs::OpenOptionsExt;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)?;
    std::io::Write::write_all(&mut file, bytes)?;
    Ok(())
}

#[cfg(windows)]
fn write_private_file(path: &Path, bytes: &[u8]) -> std::result::Result<(), GovernanceError> {
    std::fs::write(path, bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bundle() -> Storage {
        let storage = match Storage::open_in_memory() {
            Ok(storage) => storage,
            Err(error) => panic!("open storage: {error}"),
        };
        match storage.add_document(
            "policy.md",
            crate::DocKind::Text,
            "sovereign content",
            &[crate::Chunk {
                seq: 0,
                content: "sovereign content".into(),
                hierarchy_path: Vec::new(),
                heading_level: None,
                char_len: 17,
                token_estimate: 5,
                metadata: serde_json::json!({}),
            }],
        ) {
            Ok(_) => storage,
            Err(error) => panic!("add document: {error}"),
        }
    }

    fn policy() -> BundlePolicy {
        BundlePolicy {
            version: 1,
            bundle_id: "test-bundle".into(),
            allow_external_apis: false,
            allow_export: false,
            prohibited_topics: vec!["launch codes".into()],
            allowed_languages: vec!["english".into()],
            fact_check_hints: vec!["verify against source".into()],
            agents: vec![AgentPolicy::new("mcp", true, false, false)],
        }
    }

    #[test]
    fn sign_verify_and_tamper_detection() {
        let storage = bundle();
        let governance = Governance::new(&storage);
        let key = match KeyPair::generate() {
            Ok(key) => key,
            Err(error) => panic!("generate key: {error}"),
        };
        match governance.set_policy(policy()) {
            Ok(()) => {}
            Err(error) => panic!("set policy: {error}"),
        }
        let signed = match governance.sign(&key) {
            Ok(manifest) => manifest,
            Err(error) => panic!("sign: {error}"),
        };
        assert_eq!(signed.documents.len(), 1);
        let report = match governance.verify() {
            Ok(report) => report,
            Err(error) => panic!("verify: {error}"),
        };
        assert_eq!(report.chunks, 1);
        assert_eq!(report.signer, key.public_hex);

        let conn = storage.conn().lock();
        if let Err(error) = conn.execute(
            "UPDATE documents SET blake3_hash = 'tampered' WHERE path = 'policy.md'",
            [],
        ) {
            panic!("tamper: {error}");
        }
        drop(conn);
        assert!(matches!(
            governance.verify(),
            Err(GovernanceError::AttestationFailed)
        ));
    }

    #[test]
    fn traveling_policy_enforces_offline_export_and_agents() {
        let storage = bundle();
        let governance = Governance::new(&storage);
        if let Err(error) = governance.set_policy(policy()) {
            panic!("set policy: {error}");
        }
        assert!(matches!(
            governance.enforce("cli", AgentAction::ExternalApi, None),
            Err(GovernanceError::PolicyDenied { .. })
        ));
        assert!(matches!(
            governance.enforce("cli", AgentAction::Export, None),
            Err(GovernanceError::PolicyDenied { .. })
        ));
        assert!(
            governance
                .enforce("cli", AgentAction::Search, Some("normal question"))
                .is_ok()
        );
        assert!(matches!(
            governance.enforce("mcp", AgentAction::Search, None),
            Err(GovernanceError::PolicyDenied { .. })
        ));
        assert!(matches!(
            governance.enforce("cli", AgentAction::Read, Some("show launch codes now")),
            Err(GovernanceError::PolicyDenied { .. })
        ));
        assert!(matches!(
            governance.enforce("cli", AgentAction::Search, Some("አማርኛ ጥያቄ")),
            Err(GovernanceError::PolicyDenied { .. })
        ));
        assert!(governance.enforce("sdk", AgentAction::Write, None).is_err());
    }

    #[test]
    fn key_file_roundtrip_and_hex_validation() {
        let dir = match tempfile::tempdir() {
            Ok(dir) => dir,
            Err(error) => panic!("temp dir: {error}"),
        };
        let key = match KeyPair::generate() {
            Ok(key) => key,
            Err(error) => panic!("generate: {error}"),
        };
        let path = dir.path().join("agent.key");
        if let Err(error) = key.write(&path) {
            panic!("write key: {error}");
        }
        let restored = match KeyPair::read(&path) {
            Ok(restored) => restored,
            Err(error) => panic!("read key: {error}"),
        };
        assert_eq!(restored.public_hex, key.public_hex);
        assert!(decode_hex("abc").is_err());
        assert!(decode_hex("zz").is_err());
        assert_eq!(decode_hex("00Ff").expect("valid hex"), vec![0x00, 0xff]);
    }

    #[test]
    fn unsigned_bundle_reports_not_signed() {
        let storage = bundle();
        let governance = Governance::new(&storage);
        assert!(matches!(
            governance.verify(),
            Err(GovernanceError::NotSigned)
        ));
    }
}
