//! Benchmark for the predictor.
//!
//! Plays full games (same rules as the site, minus the clock) against every
//! simulated player in every mode, and prints the computer's hit rate and
//! win rate. There are two sets of players with different habits (set A in
//! `players.rs`, set B in `more_players.rs`); a change to the predictor
//! should help on both. Everything is seeded, so runs are repeatable.
//!
//!   cargo run --release -p bench                  # all modes
//!   cargo run --release -p bench -- --mode 10     # one mode
//!   cargo run --release -p bench -- --games 500   # more games per player
//!
//! With `--data <file>` (repeatable) it instead replays recorded human
//! sequences against the predictor; see `replay.rs` for the file format.
//!
//!   cargo run --release -p bench -- --data crates/bench/data/digits_1_to_9.txt

mod more_players;
mod players;
mod replay;

use std::time::Instant;

use mind_reader::{Game, Rng, Status};

/// The modes offered on the site.
const MODES: [u8; 7] = [10, 2, 3, 5, 20, 26, 100];
/// Stops a game that somehow never ends.
const MAX_ROUNDS: usize = 1_000;

struct Options {
    games: usize,
    modes: Vec<u8>,
    data: Vec<String>,
}

fn parse_args() -> Options {
    let mut options = Options {
        games: 200,
        modes: MODES.to_vec(),
        data: Vec::new(),
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let value = args.next().unwrap_or_default();
        match arg.as_str() {
            "--games" => options.games = value.parse().expect("--games takes a number"),
            "--mode" => options.modes = vec![value.parse().expect("--mode takes a number")],
            "--data" => options.data.push(value),
            _ => panic!("unknown argument {arg}"),
        }
    }
    options
}

#[derive(Default)]
struct Tally {
    rounds: usize,
    hits: usize,
    games: usize,
    computer_wins: usize,
}

impl Tally {
    fn hit_rate(&self) -> f64 {
        self.hits as f64 / self.rounds.max(1) as f64
    }

    fn win_rate(&self) -> f64 {
        self.computer_wins as f64 / self.games.max(1) as f64
    }
}

fn play(n: u8, factory: players::Factory, seed: u64) -> (usize, usize, bool) {
    let mut rng = Rng::new(seed);
    let mut player = factory(n, &mut rng);
    let mut game = Game::new(n, seed ^ 0x5DEE_CE66).expect("valid mode");
    while !game.status().is_over() && game.rounds() < MAX_ROUNDS {
        let pick = player.pick(game.history(), &mut rng);
        game.play(pick + 1).expect("pick in range");
    }
    (
        game.rounds(),
        game.hits(),
        game.status() == Status::ComputerWon,
    )
}

fn main() {
    let options = parse_args();
    if !options.data.is_empty() {
        replay::run(&options.data);
        return;
    }
    let started = Instant::now();
    let mut total_rounds = 0;
    let mut scores = Vec::new();

    for &n in &options.modes {
        let chance = 1.0 / f64::from(n);
        println!("\n{n} choices (chance {:.1}%)", chance * 100.0);
        let sets = [("A", players::roster(n)), ("B", more_players::roster())];
        let mut row = Vec::new();
        for (s, (set, roster)) in sets.into_iter().enumerate() {
            println!("  set {set:<11} {:>8} {:>10}", "hit rate", "computer");
            println!("  {:<15} {:>8} {:>10}", "", "", "wins");
            let mut lifts = Vec::new();
            let mut wins = Vec::new();
            for (p, (name, factory)) in roster.into_iter().enumerate() {
                let mut tally = Tally::default();
                for g in 0..options.games {
                    let seed =
                        (u64::from(n) << 40) ^ ((s as u64) << 32) ^ ((p as u64) << 24) ^ g as u64;
                    let (rounds, hits, won) = play(n, factory, seed);
                    tally.rounds += rounds;
                    tally.hits += hits;
                    tally.games += 1;
                    tally.computer_wins += usize::from(won);
                }
                total_rounds += tally.rounds;
                println!(
                    "  {:<15} {:>7.1}% {:>9.1}%",
                    name,
                    tally.hit_rate() * 100.0,
                    tally.win_rate() * 100.0
                );
                if name != "random" {
                    lifts.push(tally.hit_rate() / chance);
                    wins.push(tally.win_rate());
                }
            }
            // Geometric mean, so one very predictable player can't dominate.
            let lift = (lifts.iter().map(|l| l.ln()).sum::<f64>() / lifts.len() as f64).exp();
            let win = wins.iter().sum::<f64>() / wins.len() as f64;
            println!(
                "  score: {lift:.3}x chance, computer wins {:.1}% (non-random players)\n",
                win * 100.0
            );
            row.push((lift, win));
        }
        scores.push((n, row));
    }

    println!("summary (geometric mean hit-rate lift over chance, mean computer win rate)");
    println!("  {:>11}  {:>15}  {:>15}", "", "set A", "set B");
    for (n, row) in &scores {
        print!("  {n:>3} choices:");
        for (lift, win) in row {
            print!("  {lift:>6.3}x {:>5.1}%", win * 100.0);
        }
        println!();
    }
    let elapsed = started.elapsed();
    println!(
        "  {total_rounds} rounds in {:.1}s ({:.1} us per round)",
        elapsed.as_secs_f64(),
        elapsed.as_secs_f64() * 1e6 / total_rounds as f64
    );
}
