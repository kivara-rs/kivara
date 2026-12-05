//! Lightweight LAN knowledge mesh with authenticated bundle transfer.
//!
//! The protocol is deliberately small and pure Rust: a fixed magic header,
//! a length-prefixed JSON envelope over TCP, and Ed25519 signatures over the
//! exact bundle bytes. Discovery uses a bounded UDP probe; no external C
//! library, daemon or Python runtime is involved.
//!
//! Receivers verify the signature **before** writing anything to disk, so a
//! malicious peer cannot plant a tampered `.kiv` bundle.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::path::Path;
use std::time::Duration;

use base64::Engine;
use ed25519_dalek::{Signature, Signer, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::Result;
use crate::governance::{KEY_BYTES, SIGNATURE_BYTES, to_hex};

/// Protocol magic bytes.
pub const MESH_MAGIC: &[u8; 8] = b"KIVMESH1";
/// Default TCP/UDP port used by `kivara mesh`.
pub const DEFAULT_MESH_PORT: u16 = 48_765;
/// Maximum accepted envelope payload (64 MiB).
pub const MAX_MESH_BYTES: usize = 64 * 1024 * 1024;
/// Default network timeout.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(2);

/// Errors raised by mesh operations.
#[derive(Debug, Error)]
pub enum MeshError {
    /// The peer spoke an incompatible protocol.
    #[error("mesh protocol error: {0}")]
    Protocol(String),
    /// An envelope exceeded [`MAX_MESH_BYTES`].
    #[error("mesh payload too large: {0} bytes")]
    TooLarge(usize),
    /// Signature verification failed.
    #[error("mesh bundle signature is invalid")]
    SignatureInvalid,
    /// Network or filesystem I/O failed.
    #[error("mesh io error: {0}")]
    Io(#[from] std::io::Error),
    /// Key bytes were malformed.
    #[error("mesh key error: {0}")]
    Key(String),
    /// JSON envelope was malformed.
    #[error("mesh json error: {0}")]
    Json(#[from] serde_json::Error),
}

/// One request on the mesh TCP protocol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeshRequest {
    /// Liveness/name probe.
    Ping,
    /// Request one named bundle.
    Fetch {
        /// Bundle file name advertised by the peer.
        name: String,
    },
}

/// One response on the mesh TCP protocol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeshResponse {
    /// Liveness response.
    Pong {
        /// Advertising node name.
        node: String,
        /// Names of shared bundles.
        bundles: Vec<String>,
    },
    /// Signed bundle bytes.
    Bundle {
        /// Bundle file name.
        name: String,
        /// Base64-encoded bytes.
        payload: String,
        /// Hex Ed25519 signature.
        signature: String,
        /// Hex Ed25519 public key.
        public_key: String,
    },
    /// Structured peer-side failure.
    Error(String),
}

/// UDP discovery announcement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Announcement {
    /// Advertising node name.
    pub node: String,
    /// TCP port accepting mesh requests.
    pub port: u16,
}

fn encode_envelope<T: Serialize>(value: &T) -> Result<Vec<u8>, MeshError> {
    let json = serde_json::to_vec(value)?;
    if json.len() > MAX_MESH_BYTES {
        return Err(MeshError::TooLarge(json.len()));
    }
    let length = u32::try_from(json.len()).map_err(|_| MeshError::TooLarge(json.len()))?;
    let mut out = Vec::with_capacity(MESH_MAGIC.len() + 4 + json.len());
    out.extend_from_slice(MESH_MAGIC);
    out.extend_from_slice(&length.to_le_bytes());
    out.extend_from_slice(&json);
    Ok(out)
}

/// Decodes a length-prefixed envelope from raw bytes.
///
/// # Errors
/// Fails on a bad magic header, truncated body or malformed JSON.
pub fn decode_envelope<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, MeshError> {
    if bytes.len() < MESH_MAGIC.len() + 4 || &bytes[..MESH_MAGIC.len()] != MESH_MAGIC {
        return Err(MeshError::Protocol("missing mesh magic header".into()));
    }
    let length = u32::from_le_bytes([
        bytes[MESH_MAGIC.len()],
        bytes[MESH_MAGIC.len() + 1],
        bytes[MESH_MAGIC.len() + 2],
        bytes[MESH_MAGIC.len() + 3],
    ]) as usize;
    if length > MAX_MESH_BYTES {
        return Err(MeshError::TooLarge(length));
    }
    let body = bytes
        .get(MESH_MAGIC.len() + 4..MESH_MAGIC.len() + 4 + length)
        .ok_or_else(|| MeshError::Protocol("truncated envelope".into()))?;
    serde_json::from_slice(body).map_err(MeshError::Json)
}

fn read_envelope<T: serde::de::DeserializeOwned>(stream: &mut TcpStream) -> Result<T, MeshError> {
    let mut header = [0u8; MESH_MAGIC.len() + 4];
    stream.read_exact(&mut header)?;
    let length = u32::from_le_bytes([
        header[MESH_MAGIC.len()],
        header[MESH_MAGIC.len() + 1],
        header[MESH_MAGIC.len() + 2],
        header[MESH_MAGIC.len() + 3],
    ]) as usize;
    if &header[..MESH_MAGIC.len()] != MESH_MAGIC {
        return Err(MeshError::Protocol("missing mesh magic header".into()));
    }
    if length > MAX_MESH_BYTES {
        return Err(MeshError::TooLarge(length));
    }
    let mut body = vec![0u8; length];
    stream.read_exact(&mut body)?;
    serde_json::from_slice(&body).map_err(MeshError::Json)
}

/// Serializes a UDP announcement.
///
/// # Errors
/// Fails on JSON serialization errors.
pub fn encode_announcement(announcement: &Announcement) -> Result<Vec<u8>, MeshError> {
    serde_json::to_vec(announcement).map_err(MeshError::Json)
}

/// Parses a UDP announcement.
///
/// # Errors
/// Fails on malformed JSON.
pub fn parse_announcement(bytes: &[u8]) -> Result<Announcement, MeshError> {
    serde_json::from_slice(bytes).map_err(MeshError::Json)
}

/// Serves one authenticated request, then returns.
///
/// Production callers loop over `serve_once`; tests can spawn a single
/// iteration on a localhost listener. The bundle is signed on the fly with
/// `key`, so `verify_bundle_bytes` succeeds on the receiving side.
///
/// # Errors
/// Fails on I/O, protocol, or signing failures.
pub fn serve_once(
    listener: &TcpListener,
    node: &str,
    bundles: &[(String, std::path::PathBuf)],
    key: &ed25519_dalek::SigningKey,
) -> Result<(), MeshError> {
    let (mut stream, _) = listener.accept()?;
    stream.set_read_timeout(Some(DEFAULT_TIMEOUT))?;
    stream.set_write_timeout(Some(DEFAULT_TIMEOUT))?;
    let request: MeshRequest = read_envelope(&mut stream)?;
    let response = match request {
        MeshRequest::Ping => MeshResponse::Pong {
            node: node.to_string(),
            bundles: bundles.iter().map(|(name, _)| name.clone()).collect(),
        },
        MeshRequest::Fetch { name } => {
            match bundles.iter().find(|(candidate, _)| candidate == &name) {
                None => MeshResponse::Error(format!("bundle not shared: {name}")),
                Some((_, path)) => {
                    let bytes = std::fs::read(path)?;
                    if bytes.len() > MAX_MESH_BYTES {
                        MeshResponse::Error(format!("bundle too large: {}", bytes.len()))
                    } else {
                        let signature = key.sign(&bytes);
                        MeshResponse::Bundle {
                            name: name.clone(),
                            payload: base64::engine::general_purpose::STANDARD.encode(&bytes),
                            signature: to_hex(&signature.to_bytes()),
                            public_key: to_hex(&key.verifying_key().to_bytes()),
                        }
                    }
                }
            }
        }
    };
    let envelope = encode_envelope(&response)?;
    stream.write_all(&envelope)?;
    stream.flush()?;
    Ok(())
}

/// Parses a hex Ed25519 public key for trusted-peer pinning.
///
/// # Errors
/// Fails on malformed hex or an invalid key length.
pub fn parse_public_key(hex: &str) -> std::result::Result<VerifyingKey, MeshError> {
    use crate::governance::decode_hex;

    let bytes = decode_hex(hex).map_err(|error| MeshError::Key(error.to_string()))?;
    let array: [u8; KEY_BYTES] = bytes
        .as_slice()
        .try_into()
        .map_err(|_| MeshError::Key("public key must be 32 bytes".into()))?;
    VerifyingKey::from_bytes(&array).map_err(|error| MeshError::Key(error.to_string()))
}

/// Verifies a signed bundle payload against an optional trusted public key.
///
/// # Errors
/// Fails on malformed key/signature bytes or a failed verification.
pub fn verify_bundle_bytes(
    payload: &[u8],
    signature_hex: &str,
    public_key_hex: &str,
    trusted: Option<&VerifyingKey>,
) -> std::result::Result<VerifyingKey, MeshError> {
    use crate::governance::decode_hex;

    let key_bytes =
        decode_hex(public_key_hex).map_err(|error| MeshError::Key(error.to_string()))?;
    let key_array: [u8; KEY_BYTES] = key_bytes
        .as_slice()
        .try_into()
        .map_err(|_| MeshError::Key("public key must be 32 bytes".into()))?;
    let verifying =
        VerifyingKey::from_bytes(&key_array).map_err(|error| MeshError::Key(error.to_string()))?;
    if let Some(expected) = trusted
        && expected != &verifying
    {
        return Err(MeshError::SignatureInvalid);
    }
    let signature_bytes =
        decode_hex(signature_hex).map_err(|error| MeshError::Key(error.to_string()))?;
    let signature_array: [u8; SIGNATURE_BYTES] = signature_bytes
        .as_slice()
        .try_into()
        .map_err(|_| MeshError::Key("signature must be 64 bytes".into()))?;
    verifying
        .verify(payload, &Signature::from_bytes(&signature_array))
        .map_err(|_| MeshError::SignatureInvalid)?;
    Ok(verifying)
}

/// Fetches one bundle from a peer, verifies its signature, and writes it only
/// on success.
///
/// # Errors
/// Fails on network, protocol, verification or filesystem errors.
pub fn fetch_bundle(
    peer: SocketAddr,
    name: &str,
    trusted: Option<&VerifyingKey>,
    destination: &Path,
    timeout: Duration,
) -> Result<(VerifyingKey, usize), MeshError> {
    let mut stream = TcpStream::connect_timeout(&peer, timeout)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    let request = MeshRequest::Fetch {
        name: name.to_string(),
    };
    stream.write_all(&encode_envelope(&request)?)?;
    stream.flush()?;
    match read_envelope::<MeshResponse>(&mut stream)? {
        MeshResponse::Bundle {
            name: received,
            payload,
            signature,
            public_key,
        } => {
            if received != name {
                return Err(MeshError::Protocol(
                    "peer returned a different bundle".into(),
                ));
            }
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(payload)
                .map_err(|error| MeshError::Protocol(error.to_string()))?;
            if bytes.len() > MAX_MESH_BYTES {
                return Err(MeshError::TooLarge(bytes.len()));
            }
            let verifying = verify_bundle_bytes(&bytes, &signature, &public_key, trusted)?;
            std::fs::write(destination, &bytes)?;
            Ok((verifying, bytes.len()))
        }
        MeshResponse::Error(message) => Err(MeshError::Protocol(message)),
        MeshResponse::Pong { .. } => Err(MeshError::Protocol(
            "peer replied to PING instead of FETCH".into(),
        )),
    }
}

/// Pings a peer and returns its advertised node name and bundle names.
///
/// # Errors
/// Fails on network or protocol errors.
pub fn ping(peer: SocketAddr, timeout: Duration) -> Result<(String, Vec<String>), MeshError> {
    let mut stream = TcpStream::connect_timeout(&peer, timeout)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    stream.write_all(&encode_envelope(&MeshRequest::Ping)?)?;
    stream.flush()?;
    match read_envelope::<MeshResponse>(&mut stream)? {
        MeshResponse::Pong { node, bundles } => Ok((node, bundles)),
        other => Err(MeshError::Protocol(format!(
            "unexpected response: {other:?}"
        ))),
    }
}

/// Sends one UDP discovery probe and collects announcements until `timeout`.
///
/// Broadcast may be unavailable in sandboxed networks; unicast localhost is
/// always attempted so the same code works for tests and single-host meshes.
#[must_use]
pub fn discover(port: u16, timeout: Duration) -> Vec<(SocketAddr, Announcement)> {
    let socket = match UdpSocket::bind("0.0.0.0:0") {
        Ok(socket) => socket,
        Err(_) => return Vec::new(),
    };
    let _ = socket.set_read_timeout(Some(timeout));
    let announcement = Announcement {
        node: String::new(),
        port,
    };
    let probe = encode_announcement(&announcement).unwrap_or_default();
    let _ = socket.send_to(&probe, SocketAddr::from(([127, 0, 0, 1], port)));
    let _ = socket.send_to(&probe, SocketAddr::from(([255, 255, 255, 255], port)));
    let mut found = Vec::new();
    let mut buffer = [0u8; 1024];
    while let Ok((bytes, peer)) = socket.recv_from(&mut buffer) {
        if let Ok(announced) = parse_announcement(&buffer[..bytes])
            && !announced.node.is_empty()
        {
            found.push((peer, announced));
        }
        if found.len() >= 64 {
            break;
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::governance::KeyPair;

    fn key() -> ed25519_dalek::SigningKey {
        match KeyPair::generate() {
            Ok(pair) => pair.signing,
            Err(error) => panic!("keygen: {error}"),
        }
    }

    #[test]
    fn envelope_and_announcement_roundtrip() {
        let request = MeshRequest::Fetch {
            name: "main.kiv".into(),
        };
        let bytes = encode_envelope(&request).expect("encode");
        assert_eq!(
            decode_envelope::<MeshRequest>(&bytes).expect("decode"),
            request
        );
        let mut corrupt = bytes.clone();
        corrupt[0] = 0;
        assert!(decode_envelope::<MeshRequest>(&corrupt).is_err());
        let announcement = Announcement {
            node: "alpha".into(),
            port: DEFAULT_MESH_PORT,
        };
        let encoded = encode_announcement(&announcement).expect("encode");
        assert_eq!(parse_announcement(&encoded).expect("parse"), announcement);
    }

    #[test]
    fn authenticated_bundle_transfer_and_tamper_rejection() {
        let dir = match tempfile::tempdir() {
            Ok(dir) => dir,
            Err(error) => panic!("temp: {error}"),
        };
        let source = dir.path().join("main.kiv");
        std::fs::write(&source, b"signed kiv bundle bytes").expect("write source");
        let signing = key();
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let peer = listener.local_addr().expect("addr");
        let shared = vec![("main.kiv".to_string(), source.clone())];
        let server_key = signing.clone();
        let handle = std::thread::spawn(move || {
            // One iteration for PING, one for FETCH.
            for _ in 0..2 {
                serve_once(&listener, "alpha", &shared, &server_key)?;
            }
            Ok::<(), MeshError>(())
        });

        let (node, bundles) = ping(peer, Duration::from_secs(2)).expect("ping");
        assert_eq!(node, "alpha");
        assert_eq!(bundles, vec!["main.kiv"]);

        let destination = dir.path().join("received.kiv");
        let (verified, bytes) = fetch_bundle(
            peer,
            "main.kiv",
            Some(&signing.verifying_key()),
            &destination,
            Duration::from_secs(2),
        )
        .expect("fetch");
        assert_eq!(bytes, 23);
        assert_eq!(verified, signing.verifying_key());
        assert_eq!(
            std::fs::read(&destination).expect("read"),
            b"signed kiv bundle bytes"
        );
        handle.join().expect("server thread").expect("mesh server");

        // A signature over different bytes must be rejected before any write.
        let payload = b"tampered bundle";
        let signature = signing.sign(payload);
        assert!(
            verify_bundle_bytes(
                b"different bundle",
                &to_hex(&signature.to_bytes()),
                &to_hex(&signing.verifying_key().to_bytes()),
                None,
            )
            .is_err()
        );
    }
}
