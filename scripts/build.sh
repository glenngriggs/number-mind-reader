#!/usr/bin/env bash
# Builds the site into dist/.
#
# The WebAssembly bundle goes into a folder named after a hash of its
# contents, and index.html is pointed at it. That way a browser that still
# has an old build cached never mixes it with a new page.
#
# Needs the wasm32 target and a wasm-bindgen CLI that matches the version
# pinned in crates/web/Cargo.toml:
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli --version <version> --locked
set -euo pipefail

cd "$(dirname "$0")/.."

cargo build --locked --release --target wasm32-unknown-unknown -p mind-reader-web

rm -rf dist
mkdir -p dist
cp -r site/. dist/
wasm-bindgen \
  --target web \
  --no-typescript \
  --out-dir dist/pkg \
  target/wasm32-unknown-unknown/release/mind_reader_web.wasm

hash=$(cat dist/pkg/* dist/style.css | sha256sum | cut -c1-12)
mv dist/pkg "dist/pkg-$hash"
sed -i \
  -e "s|\./pkg/|./pkg-$hash/|" \
  -e "s|href=\"style.css\"|href=\"style.css?v=$hash\"|" \
  dist/index.html

grep -q "pkg-$hash/" dist/index.html || { echo "index.html was not updated" >&2; exit 1; }
echo "Built dist/ (bundle $hash). Serve it with: python3 -m http.server -d dist"
