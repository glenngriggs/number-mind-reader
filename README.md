# Number Mind Reader

A guessing game where the computer tries to predict the next number you'll pick.

**Play it here:** https://glenngriggs.github.io/number-mind-reader/

It's based on the [Mind Reader](https://github.com/mitmedialab/MindReader) game from the MIT Media Lab, which only had left and right. This version defaults to 1 to 10, and there's a menu with other modes: left or right, 1 to 3, 1 to 5, 1 to 20, 1 to 100, and A to Z.

## How it works

Each round the computer locks in a guess before you pick. If it's right it gets a point, and if it's wrong you get a point. Since it's only right about one time in `n` by luck, the two of you have different targets: in 1 to 10 the computer needs 5 and you need 42. The targets are worked out so that picking at random gives you about a 50/50 chance of winning.

The guess comes from a bunch of small predictors running side by side:

- which picks you favor, over the whole game and lately
- short patterns in your picks
- how far you jump from one pick to the next
- how you react after the computer catches you, or after seeing its last guess
- picks you haven't made in a while

Every predictor is scored on how well it did on recent rounds, and the better ones get more say in the next guess.

## Layout

```
crates/engine   the predictor and game rules (plain Rust, no dependencies)
crates/web      the browser front end, compiled to WebAssembly
site            index.html and style.css (the build copies these into dist/)
```

## Running it locally

You need Rust, the `wasm32-unknown-unknown` target, and a `wasm-bindgen` CLI that matches the version in `crates/web/Cargo.toml`.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
./scripts/build.sh
python3 -m http.server -d dist
```

Then open http://localhost:8000.

Tests:

```sh
cargo test
```

Pushing to `main` runs the tests and deploys the site to GitHub Pages.
