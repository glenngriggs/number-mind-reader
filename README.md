# Number Mind Reader

A guessing game where the computer tries to predict the next number you'll pick.

**Play it here:** https://glenngriggs.github.io/number-mind-reader/

It's based on the [Mind Reader](https://github.com/mitmedialab/MindReader) game from the MIT Media Lab, which only had left and right. This version defaults to 1 to 10, and there's a menu with other modes: left or right, 1 to 3, 1 to 5, 1 to 20, 1 to 100, and A to Z.

## How it works

Each round the computer locks in a guess before you pick. If it's right it gets a point, and if it's wrong you get a point. Since it's only right about one time in `n` by luck, the two of you have different targets: in 1 to 10 the computer needs 5 and you need 42. The targets are worked out so that picking at random gives you about a 50/50 chance of winning.

The guess comes from a bunch of predictors running side by side:

- a model of your habits that learns as you play, like avoiding repeats, moving up or down by one, keeping a run going (2, 4, 6...), jumping to the mirror number at the other end, staying close to your last pick, or steering clear of the computer's last guess. It also notices if you like even or odd numbers, high or low ones, or the ends of the board, but it doesn't assume anything about that until you show it
- which picks you favor, and how far you tend to jump, over the whole game and lately
- short patterns in your picks, and loops you keep coming back to even if you slip now and then
- what you do after the computer catches you or misses, and how you react to its last guess
- picks you haven't made in a while, the ones you've used least, and how far back into your recent picks you tend to go

Each predictor has a weight. After every round, the ones that saw your pick coming gain weight and the rest lose some, and when a few of them agree their votes add up. It also keeps a small tally of any picks you lean towards that none of the predictors explain. The habit model starts out with the most say, but if one predictor is clearly reading you better than the combined guess, the computer switches to it within a few rounds.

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
