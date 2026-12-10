#!/usr/bin/env bash
# Builds the WebAssembly bundle into site/pkg.
#
# Needs the wasm32 target and a wasm-bindgen CLI that matches the version
# pinned in crates/web/Cargo.toml:
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli --version <version> --locked
set -euo pipefail

cd "$(dirname "$0")/.."

cargo build --locked --release --target wasm32-unknown-unknown -p mind-reader-web
wasm-bindgen \
  --target web \
  --no-typescript \
  --out-dir site/pkg \
  target/wasm32-unknown-unknown/release/mind_reader_web.wasm

echo "Built site/pkg. Serve the site folder, e.g. python3 -m http.server -d site"
