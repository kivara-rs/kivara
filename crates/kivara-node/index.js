// Minimal loader for the platform-specific Kivara native binding built by
// `napi build --release --platform` (or `maturin`-style CI packaging).
'use strict';

const { join } = require('path');

// `napi build --release --platform` emits an ABI-flavoured filename such as
// `kivara-node.win32-x64-msvc.node`; try the plain name first, then the
// platform/arch and platform/arch/ABI variants so both `napi build` with and
// without `--platform` load correctly.
const candidates = [
  join(__dirname, 'kivara-node.node'),
  join(__dirname, `kivara-node.${process.platform}-${process.arch}.node`),
  join(__dirname, `kivara-node.${process.platform}-${process.arch}-msvc.node`),
  join(__dirname, `kivara-node.${process.platform}-${process.arch}-gnu.node`),
];

let native = null;
for (const candidate of candidates) {
  try {
    native = require(candidate);
    break;
  } catch (error) {
    // try the next candidate
  }
}

if (native === null) {
  throw new Error(
    'kivara native binding not found; build it with `npm run build` (napi build --release --platform)'
  );
}

module.exports = {
  Kivara: native.Kivara,
  providerMatrix: native.providerMatrix,
  securityScan: native.securityScan,
};
