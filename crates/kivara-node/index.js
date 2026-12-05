// Minimal loader for the platform-specific Kivara native binding built by
// `napi build --release --platform` (or `maturin`-style CI packaging).
'use strict';

const { join } = require('path');

const candidates = [
  join(__dirname, 'kivara-node.node'),
  join(__dirname, `kivara-node.${process.platform}-${process.arch}.node`),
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

module.exports = { Kivara: native.Kivara };
