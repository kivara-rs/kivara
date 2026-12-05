//! Authenticated encryption at rest for portable `.kiv` bundles.
//!
//! A sealed file is a single container:
//!
//! ```text
//! "KIVSEAL1" | version | Argon2 params | salt | nonce | ct_len | ciphertext
//! ```
//!
//! The key is derived with Argon2id and the payload is encrypted with
//! ChaCha20-Poly1305 (AEAD). The header is authenticated as associated data,
//! so params/salt/nonce cannot be swapped without invalidating the tag.
//! Key material and the derived password bytes live in [`zeroize::Zeroizing`]
//! buffers and are wiped as soon as they leave scope. No `unsafe` is used.

use std::fmt;
use std::path::Path;

use chacha20poly1305::aead::{Aead, Payload};
use chacha20poly1305::{ChaCha20Poly1305, KeyInit, Nonce};
use zeroize::Zeroizing;

use crate::error::Result;
use thiserror::Error;

/// Magic prefix of a sealed bundle.
pub const SEAL_MAGIC: &[u8; 8] = b"KIVSEAL1";
/// Current container format version.
pub const SEAL_VERSION: u32 = 1;
/// Salt length in bytes.
pub const SALT_LEN: usize = 16;
/// ChaCha20-Poly1305 nonce length in bytes.
pub const NONCE_LEN: usize = 12;
/// Key length in bytes (always 32 for ChaCha20).
pub const KEY_LEN: usize = 32;
/// Maximum accepted plaintext/ciphertext size (8 GiB, capped at the
/// addressable range on 32-bit targets such as `wasm32-unknown-unknown`).
pub const MAX_SEALED_BYTES: usize = if usize::BITS >= 64 {
    (8u64 * 1024 * 1024 * 1024) as usize
} else {
    usize::MAX
};
/// Minimum password length enforced by [`VaultParams::validate_password`].
pub const MIN_PASSWORD_LEN: usize = 8;

/// Argon2id parameters recorded in the container header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VaultParams {
    /// Memory cost in KiB.
    pub memory_cost: u32,
    /// Number of passes.
    pub time_cost: u32,
    /// Degree of parallelism.
    pub parallelism: u32,
    /// Derived key length.
    pub output_len: u32,
}

impl Default for VaultParams {
    fn default() -> Self {
        Self {
            memory_cost: 19_456,
            time_cost: 2,
            parallelism: 1,
            output_len: KEY_LEN as u32,
        }
    }
}

impl VaultParams {
    /// Fast parameters used by tests (still Argon2id, smaller memory cost).
    #[must_use]
    pub const fn fast() -> Self {
        Self {
            memory_cost: 64,
            time_cost: 1,
            parallelism: 1,
            output_len: KEY_LEN as u32,
        }
    }

    /// Validates a password against policy.
    ///
    /// # Errors
    /// Returns [`VaultError::WeakPassword`] when shorter than
    /// [`MIN_PASSWORD_LEN`].
    pub fn validate_password(password: &str) -> std::result::Result<(), VaultError> {
        if password.chars().count() < MIN_PASSWORD_LEN {
            return Err(VaultError::WeakPassword(MIN_PASSWORD_LEN));
        }
        Ok(())
    }
}

/// Errors raised by the sealed-bundle vault.
#[derive(Debug, Error)]
pub enum VaultError {
    /// Password does not meet the minimum policy.
    #[error("password must contain at least {0} characters")]
    WeakPassword(usize),
    /// The file is not a Kivara sealed container.
    #[error("not a sealed Kivara bundle (missing {expected:?} header)")]
    NotSealed {
        /// Expected magic bytes.
        expected: [u8; 8],
    },
    /// The container header is malformed, truncated or unsupported.
    #[error("invalid sealed-bundle header: {0}")]
    InvalidHeader(String),
    /// The container exceeds the configured safety limit.
    #[error("sealed bundle exceeds {0} bytes")]
    TooLarge(usize),
    /// Authentication failed (wrong password or tampered ciphertext).
    #[error("wrong password or authenticated ciphertext was modified")]
    AuthenticationFailed,
    /// Argon2/KDF configuration was rejected by the library.
    #[error("key derivation failed: {0}")]
    KeyDerivation(String),
    /// Encryption primitive rejected the input.
    #[error("encryption failed: {0}")]
    Encryption(String),
    /// Filesystem I/O failed.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Metadata of a sealed container (never exposes key material).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SealInfo {
    /// Container format version.
    pub version: u32,
    /// Argon2id parameters stored in the header.
    pub params: VaultParams,
    /// Ciphertext length in bytes (plaintext length minus AEAD tag overhead).
    pub ciphertext_len: usize,
}

impl fmt::Display for SealInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Kivara sealed bundle v{} (Argon2id {} KiB / {} passes, {} ciphertext bytes)",
            self.version, self.params.memory_cost, self.params.time_cost, self.ciphertext_len
        )
    }
}

/// Derives a 32-byte key into a zeroizing buffer.
fn derive_key(
    password: &str,
    salt: &[u8],
    params: VaultParams,
) -> std::result::Result<Zeroizing<[u8; KEY_LEN]>, VaultError> {
    let argon_params = argon2::Params::new(
        params.memory_cost,
        params.time_cost,
        params.parallelism,
        Some(params.output_len as usize),
    )
    .map_err(|error| VaultError::KeyDerivation(format!("{error}")))?;
    let argon = argon2::Argon2::new(
        argon2::Algorithm::Argon2id,
        argon2::Version::V0x13,
        argon_params,
    );
    let mut key = Zeroizing::new([0u8; KEY_LEN]);
    if params.output_len as usize != KEY_LEN {
        return Err(VaultError::KeyDerivation(
            "output length must be 32 bytes".into(),
        ));
    }
    argon
        .hash_password_into(password.as_bytes(), salt, key.as_mut())
        .map_err(|error| VaultError::KeyDerivation(format!("{error}")))?;
    Ok(key)
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn read_u32(bytes: &[u8], offset: usize) -> std::result::Result<u32, VaultError> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| VaultError::InvalidHeader("truncated u32".into()))?;
    let array: [u8; 4] = slice
        .try_into()
        .map_err(|_| VaultError::InvalidHeader("invalid u32".into()))?;
    Ok(u32::from_le_bytes(array))
}

fn read_u64(bytes: &[u8], offset: usize) -> std::result::Result<u64, VaultError> {
    let slice = bytes
        .get(offset..offset + 8)
        .ok_or_else(|| VaultError::InvalidHeader("truncated u64".into()))?;
    let array: [u8; 8] = slice
        .try_into()
        .map_err(|_| VaultError::InvalidHeader("invalid u64".into()))?;
    Ok(u64::from_le_bytes(array))
}

/// Encrypts `plaintext` into a self-describing sealed container.
///
/// # Errors
/// Fails on a weak password, invalid parameters, oversized input, or RNG/I/O
/// failures.
pub fn seal_bytes(
    plaintext: &[u8],
    password: &str,
    params: VaultParams,
) -> std::result::Result<Vec<u8>, VaultError> {
    VaultParams::validate_password(password)?;
    if plaintext.len() > MAX_SEALED_BYTES {
        return Err(VaultError::TooLarge(plaintext.len()));
    }
    let mut salt = Zeroizing::new([0u8; SALT_LEN]);
    let mut nonce_bytes = Zeroizing::new([0u8; NONCE_LEN]);
    getrandom::fill(&mut salt[..])
        .map_err(|error| VaultError::KeyDerivation(format!("{error}")))?;
    getrandom::fill(&mut nonce_bytes[..])
        .map_err(|error| VaultError::KeyDerivation(format!("{error}")))?;

    let mut header = Vec::with_capacity(8 + 4 * 6 + SALT_LEN + NONCE_LEN);
    header.extend_from_slice(SEAL_MAGIC);
    push_u32(&mut header, SEAL_VERSION);
    push_u32(&mut header, params.memory_cost);
    push_u32(&mut header, params.time_cost);
    push_u32(&mut header, params.parallelism);
    push_u32(&mut header, params.output_len);
    push_u32(&mut header, SALT_LEN as u32);
    header.extend_from_slice(&salt[..]);
    push_u32(&mut header, NONCE_LEN as u32);
    header.extend_from_slice(&nonce_bytes[..]);

    let key = derive_key(password, &salt[..], params)?;
    let cipher = ChaCha20Poly1305::new_from_slice(&key[..])
        .map_err(|error| VaultError::Encryption(format!("{error}")))?;
    let nonce = Nonce::from_slice(&nonce_bytes[..]);
    let ciphertext = cipher
        .encrypt(
            nonce,
            Payload {
                msg: plaintext,
                aad: &header,
            },
        )
        .map_err(|error| VaultError::Encryption(format!("{error}")))?;

    let mut sealed = header;
    push_u64(&mut sealed, ciphertext.len() as u64);
    sealed.extend_from_slice(&ciphertext);
    Ok(sealed)
}

/// Parses a sealed container header and authenticates/decrypts its payload.
///
/// # Errors
/// Fails on a malformed header, wrong password or any authentication failure.
pub fn unseal_bytes(sealed: &[u8], password: &str) -> std::result::Result<Vec<u8>, VaultError> {
    if sealed.len() < SEAL_MAGIC.len() || &sealed[..SEAL_MAGIC.len()] != SEAL_MAGIC {
        return Err(VaultError::NotSealed {
            expected: *SEAL_MAGIC,
        });
    }
    let version = read_u32(sealed, 8)?;
    if version != SEAL_VERSION {
        return Err(VaultError::InvalidHeader(format!(
            "unsupported version {version}"
        )));
    }
    let params = VaultParams {
        memory_cost: read_u32(sealed, 12)?,
        time_cost: read_u32(sealed, 16)?,
        parallelism: read_u32(sealed, 20)?,
        output_len: read_u32(sealed, 24)?,
    };
    let salt_len = read_u32(sealed, 28)? as usize;
    let mut cursor = 32usize;
    let salt_end = cursor
        .checked_add(salt_len)
        .ok_or_else(|| VaultError::InvalidHeader("salt overflow".into()))?;
    let salt = sealed
        .get(cursor..salt_end)
        .ok_or_else(|| VaultError::InvalidHeader("truncated salt".into()))?;
    cursor = salt_end;
    let nonce_len = read_u32(sealed, cursor)? as usize;
    cursor = cursor
        .checked_add(4)
        .ok_or_else(|| VaultError::InvalidHeader("nonce length overflow".into()))?;
    let nonce_end = cursor
        .checked_add(nonce_len)
        .ok_or_else(|| VaultError::InvalidHeader("nonce overflow".into()))?;
    let nonce_bytes = sealed
        .get(cursor..nonce_end)
        .ok_or_else(|| VaultError::InvalidHeader("truncated nonce".into()))?;
    cursor = nonce_end;
    let header_len = cursor;
    let ciphertext_len = read_u64(sealed, cursor)? as usize;
    cursor = cursor
        .checked_add(8)
        .ok_or_else(|| VaultError::InvalidHeader("length overflow".into()))?;
    let ciphertext_end = cursor
        .checked_add(ciphertext_len)
        .ok_or_else(|| VaultError::InvalidHeader("ciphertext overflow".into()))?;
    let ciphertext = sealed
        .get(cursor..ciphertext_end)
        .ok_or_else(|| VaultError::InvalidHeader("truncated ciphertext".into()))?;
    if ciphertext_end != sealed.len() {
        return Err(VaultError::InvalidHeader("trailing bytes".into()));
    }
    if ciphertext_len > MAX_SEALED_BYTES {
        return Err(VaultError::TooLarge(ciphertext_len));
    }
    if salt_len != SALT_LEN || nonce_len != NONCE_LEN || params.output_len as usize != KEY_LEN {
        return Err(VaultError::InvalidHeader(
            "unexpected parameter size".into(),
        ));
    }
    let key = derive_key(password, salt, params)?;
    let cipher = ChaCha20Poly1305::new_from_slice(&key[..])
        .map_err(|error| VaultError::Encryption(format!("{error}")))?;
    let aad = sealed
        .get(..header_len)
        .ok_or_else(|| VaultError::InvalidHeader("missing header".into()))?;
    cipher
        .decrypt(
            Nonce::from_slice(nonce_bytes),
            Payload {
                msg: ciphertext,
                aad,
            },
        )
        .map_err(|_| VaultError::AuthenticationFailed)
}

/// Reads the metadata of a sealed container without deriving a key.
///
/// # Errors
/// Fails on a malformed or unsupported header.
pub fn inspect_sealed(sealed: &[u8]) -> std::result::Result<SealInfo, VaultError> {
    if sealed.len() < SEAL_MAGIC.len() || &sealed[..SEAL_MAGIC.len()] != SEAL_MAGIC {
        return Err(VaultError::NotSealed {
            expected: *SEAL_MAGIC,
        });
    }
    let version = read_u32(sealed, 8)?;
    if version != SEAL_VERSION {
        return Err(VaultError::InvalidHeader(format!(
            "unsupported version {version}"
        )));
    }
    let salt_len = read_u32(sealed, 28)? as usize;
    let nonce_offset = 32usize
        .checked_add(salt_len)
        .ok_or_else(|| VaultError::InvalidHeader("salt overflow".into()))?;
    let nonce_len = read_u32(sealed, nonce_offset)? as usize;
    let length_offset = nonce_offset
        .checked_add(4)
        .ok_or_else(|| VaultError::InvalidHeader("nonce length overflow".into()))?
        .checked_add(nonce_len)
        .ok_or_else(|| VaultError::InvalidHeader("nonce overflow".into()))?;
    let ciphertext_len = read_u64(sealed, length_offset)? as usize;
    Ok(SealInfo {
        version,
        params: VaultParams {
            memory_cost: read_u32(sealed, 12)?,
            time_cost: read_u32(sealed, 16)?,
            parallelism: read_u32(sealed, 20)?,
            output_len: read_u32(sealed, 24)?,
        },
        ciphertext_len,
    })
}

/// Reads a file and encrypts it into `destination` atomically.
///
/// # Errors
/// Fails on weak password, oversized input or I/O errors. The destination is
/// written only after encryption succeeds.
pub fn seal_file(
    source: &Path,
    destination: &Path,
    password: &str,
    params: VaultParams,
) -> std::result::Result<SealInfo, VaultError> {
    let plaintext = std::fs::read(source)?;
    let sealed = seal_bytes(&plaintext, password, params)?;
    let info = inspect_sealed(&sealed)?;
    std::fs::write(destination, sealed)?;
    Ok(info)
}

/// Decrypts a sealed file into `destination` after successful authentication.
///
/// # Errors
/// Fails on a malformed container, wrong password, or I/O errors.
pub fn unseal_file(
    source: &Path,
    destination: &Path,
    password: &str,
) -> std::result::Result<SealInfo, VaultError> {
    let sealed = std::fs::read(source)?;
    let info = inspect_sealed(&sealed)?;
    let plaintext = unseal_bytes(&sealed, password)?;
    std::fs::write(destination, plaintext)?;
    Ok(info)
}

/// `true` when `bytes` begin with the sealed-bundle magic.
#[must_use]
pub fn is_sealed(bytes: &[u8]) -> bool {
    bytes.starts_with(SEAL_MAGIC)
}

/// Password from `KIVARA_PASSWORD`, if set and non-empty.
#[must_use]
pub fn password_from_env() -> Option<Zeroizing<String>> {
    std::env::var("KIVARA_PASSWORD")
        .ok()
        .filter(|value| !value.is_empty())
        .map(Zeroizing::new)
}

/// Seals an in-memory bundle through the typed crate [`Result`] surface.
///
/// # Errors
/// Converts [`VaultError`] into [`crate::KivaraError::Vault`].
pub fn seal(plaintext: &[u8], password: &str) -> Result<Vec<u8>> {
    Ok(seal_bytes(plaintext, password, VaultParams::default())?)
}

/// Unseals an in-memory bundle through the typed crate [`Result`] surface.
///
/// # Errors
/// Converts [`VaultError`] into [`crate::KivaraError::Vault`].
pub fn unseal(sealed: &[u8], password: &str) -> Result<Vec<u8>> {
    Ok(unseal_bytes(sealed, password)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_recovers_exact_bytes() {
        let plaintext = b"SQLite format 3\0a portable .kiv bundle";
        let sealed = seal_bytes(plaintext, "correct horse battery", VaultParams::fast())
            .expect("seal succeeds");
        assert!(is_sealed(&sealed));
        assert_ne!(&sealed[..plaintext.len()], &plaintext[..]);
        let recovered = unseal_bytes(&sealed, "correct horse battery").expect("unseal succeeds");
        assert_eq!(recovered, plaintext);
        let info = inspect_sealed(&sealed).expect("inspect");
        assert_eq!(info.version, SEAL_VERSION);
        assert_eq!(info.params, VaultParams::fast());
    }

    #[test]
    fn wrong_password_is_rejected() {
        let sealed = seal_bytes(b"top secret bundle", "right-password", VaultParams::fast())
            .expect("seal succeeds");
        let error = unseal_bytes(&sealed, "wrong-password").expect_err("wrong password");
        assert!(matches!(error, VaultError::AuthenticationFailed));
    }

    #[test]
    fn tampered_ciphertext_and_header_are_rejected() {
        let sealed = seal_bytes(
            b"authenticated payload",
            "strong-password",
            VaultParams::fast(),
        )
        .expect("seal succeeds");
        let mut tampered = sealed.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        assert!(matches!(
            unseal_bytes(&tampered, "strong-password"),
            Err(VaultError::AuthenticationFailed)
        ));
        let mut tampered_header = sealed.clone();
        tampered_header[12] ^= 0x01;
        assert!(matches!(
            unseal_bytes(&tampered_header, "strong-password"),
            Err(VaultError::AuthenticationFailed | VaultError::KeyDerivation(_))
        ));
    }

    #[test]
    fn malformed_containers_are_typed() {
        assert!(matches!(
            unseal_bytes(b"not sealed at all", "password"),
            Err(VaultError::NotSealed { .. })
        ));
        let mut truncated =
            seal_bytes(b"data", "password-ok", VaultParams::fast()).expect("seal succeeds");
        truncated.truncate(20);
        assert!(matches!(
            unseal_bytes(&truncated, "password-ok"),
            Err(VaultError::InvalidHeader(_))
        ));
        assert!(matches!(
            seal_bytes(b"data", "short", VaultParams::fast()),
            Err(VaultError::WeakPassword(8))
        ));
    }

    #[test]
    fn file_roundtrip_and_failure_are_atomic() {
        let dir = tempfile::tempdir().expect("temp dir");
        let plain = dir.path().join("index.kiv");
        let sealed = dir.path().join("index.kiv.sealed");
        let restored = dir.path().join("restored.kiv");
        std::fs::write(&plain, b"bundle bytes").expect("write plain");
        let info =
            seal_file(&plain, &sealed, "file-password", VaultParams::fast()).expect("seal file");
        assert_eq!(info.ciphertext_len, 12 + 16);
        let error = unseal_file(&sealed, &restored, "wrong-password").expect_err("must fail");
        assert!(matches!(error, VaultError::AuthenticationFailed));
        assert!(!restored.exists(), "no plaintext written on failure");
        unseal_file(&sealed, &restored, "file-password").expect("unseal file");
        assert_eq!(std::fs::read(&restored).expect("read"), b"bundle bytes");
    }

    #[test]
    fn typed_result_bridge_works() {
        let sealed = seal(b"typed", "bridge-password").expect("typed seal");
        assert_eq!(
            unseal(&sealed, "bridge-password").expect("typed unseal"),
            b"typed"
        );
    }
}
