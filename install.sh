#!/usr/bin/env bash
# Kivara one-line installer (Linux / macOS).
#
#   curl -fsSL https://raw.githubusercontent.com/kivara-rs/kivara/main/install.sh | sh
#   KIVARA_VERSION=v0.1.6 sh install.sh          # pin a release
#   KIVARA_REPO=my-org/kivara sh install.sh      # custom fork / mirror
#   KIVARA_INSTALL_DIR=~/bin sh install.sh       # custom install dir
#
# Downloads the matching GitHub Release archive, verifies its SHA-256 against
# the release's SHA256SUMS.txt, installs `kivara`, and adds the install
# directory to PATH idempotently. Nothing is installed if verification fails.

set -euo pipefail

REPO="${KIVARA_REPO:-kivara-rs/kivara}"
VERSION="${KIVARA_VERSION:-latest}"
INSTALL_DIR="${KIVARA_INSTALL_DIR:-$HOME/.kivara/bin}"
# Optional mirror root, e.g. https://mirror.example/kivara/releases/latest/download
BASE_OVERRIDE="${KIVARA_DOWNLOAD_BASE:-}"

log() { printf '[kivara] %s\n' "$*"; }
fail() { printf '[kivara] error: %s\n' "$*" >&2; exit 1; }

OS="$(uname -s)"
ARCH="$(uname -m)"
case "$OS" in
  Linux)  PLATFORM="linux" ;;
  Darwin) PLATFORM="macos" ;;
  *) fail "unsupported OS: $OS (Kivara ships Linux and macOS binaries)" ;;
esac
case "$ARCH" in
  x86_64|amd64)  ARCH_TAG="x64" ;;
  aarch64|arm64) ARCH_TAG="arm64" ;;
  *) fail "unsupported architecture: $ARCH" ;;
esac
ASSET="kivara-${PLATFORM}-${ARCH_TAG}.tar.gz"
log "target: $OS/$ARCH → $ASSET"

if [ -n "$BASE_OVERRIDE" ]; then
  BASE="$BASE_OVERRIDE"
elif [ "$VERSION" = "latest" ]; then
  BASE="https://github.com/${REPO}/releases/latest/download"
else
  BASE="https://github.com/${REPO}/releases/download/${VERSION}"
fi

if command -v curl >/dev/null 2>&1; then
  fetch() { curl -fsSL "$1" -o "$2"; }
elif command -v wget >/dev/null 2>&1; then
  fetch() { wget -qO "$2" "$1"; }
else
  fail "curl or wget is required"
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
log "downloading $BASE/$ASSET"
fetch "$BASE/$ASSET" "$TMP/$ASSET" || fail "download failed (check KIVARA_REPO / KIVARA_VERSION)"
fetch "$BASE/SHA256SUMS.txt" "$TMP/SHA256SUMS.txt" \
  || fail "SHA256SUMS.txt not found in the release; refusing to install unverified binary"

# GNU sha256sum emits "<hash>  <name>" in text mode and "<hash> *<name>" in
# binary mode (the default on some platforms). Strip the optional '*' so both
# formats are accepted, matching install.ps1's TrimStart('*').
EXPECTED="$(awk -v name="$ASSET" '{ sub(/^\*/, "", $2); if ($2 == name) { print $1; exit } }' "$TMP/SHA256SUMS.txt")"
[ -n "$EXPECTED" ] || fail "no checksum for $ASSET in SHA256SUMS.txt"
if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL="$(sha256sum "$TMP/$ASSET" | awk '{ print $1 }')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL="$(shasum -a 256 "$TMP/$ASSET" | awk '{ print $1 }')"
else
  ACTUAL="$(openssl dgst -sha256 -r "$TMP/$ASSET" | awk '{ print $1 }')"
fi
ACTUAL="$(printf '%s' "$ACTUAL" | tr 'A-Z' 'a-z')"
EXPECTED="$(printf '%s' "$EXPECTED" | tr 'A-Z' 'a-z')"
[ "$ACTUAL" = "$EXPECTED" ] || fail "SHA-256 mismatch: expected $EXPECTED, got $ACTUAL"
log "checksum verified: $ACTUAL"

tar -xzf "$TMP/$ASSET" -C "$TMP"
BINARY="$(find "$TMP" -type f -name kivara -perm -u+x | head -n 1)"
[ -n "$BINARY" ] || fail "archive does not contain an executable 'kivara'"

mkdir -p "$INSTALL_DIR"
install -m 755 "$BINARY" "$INSTALL_DIR/kivara"
log "installed: $INSTALL_DIR/kivara"

# Idempotent PATH setup: only touch one shell profile, and only once.
PROFILE=""
case "${SHELL:-}" in
  */zsh)  PROFILE="$HOME/.zshrc" ;;
  */bash) PROFILE="$HOME/.bashrc" ;;
  *)      PROFILE="$HOME/.profile" ;;
esac
MARKER='# Added by the Kivara installer'
if [ -f "$PROFILE" ] && grep -qF "$MARKER" "$PROFILE"; then
  log "PATH already configured in $PROFILE"
else
  printf '\n%s\nexport PATH="%s:$PATH"\n' "$MARKER" "$INSTALL_DIR" >> "$PROFILE"
  log "added $INSTALL_DIR to PATH in $PROFILE"
fi
export PATH="$INSTALL_DIR:$PATH"

"$INSTALL_DIR/kivara" --version >/dev/null 2>&1 \
  || fail "installed binary did not run (unsupported libc?)"
log "done: $("$INSTALL_DIR/kivara" --version 2>&1 | head -n 1)"
log "open a new terminal or run: source $PROFILE"
