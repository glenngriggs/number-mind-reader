//! Simulated players with habits people are known to have when they try to
//! be random. None of them is a real person, but together they cover the
//! usual tells: avoiding repeats, evening things out, favorite numbers,
//! small steps, short loops, reacting to being caught, and switching tactics.
//!
//! Picks are zero-based (`0..n`).

use mind_reader::{History, Rng};

pub trait Player {
    fn pick(&mut self, history: &History, rng: &mut Rng) -> u8;
}

/// Builds a fresh player of a given kind for an `n`-choice game.
pub type Factory = fn(u8, &mut Rng) -> Box<dyn Player>;

/// All players used by the benchmark, by name.
pub fn roster(n: u8) -> Vec<(&'static str, Factory)> {
    let mut players: Vec<(&'static str, Factory)> = vec![
        ("random", |_, _| Box::new(Uniform)),
        ("avoid-recent", |n, _| Box::new(AvoidRecent::new(n))),
        ("balancer", |_, _| Box::new(Balancer)),
        ("favorites", |n, _| Box::new(Favorites::new(n))),
        ("walker", |_, _| Box::new(Walker)),
        ("looper", |n, rng| Box::new(Looper::new(n, rng))),
        ("reactive", |n, rng| Box::new(Reactive::new(n, rng))),
        ("guess-avoider", |_, _| Box::new(GuessAvoider)),
        ("switcher", |n, rng| Box::new(Switcher::new(n, rng))),
        ("mixed", |n, rng| Box::new(Mixed::new(n, rng))),
    ];
    if n == 26 {
        players.push(("typist", |_, _| Box::new(Typist)));
    }
    players
}

fn sample(weights: &[f64], rng: &mut Rng) -> u8 {
    let total: f64 = weights.iter().sum();
    let mut x = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * total;
    for (i, w) in weights.iter().enumerate() {
        if x < *w {
            return i as u8;
        }
        x -= w;
    }
    (weights.len() - 1) as u8
}

fn chance(rng: &mut Rng, p: f64) -> bool {
    ((rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64) < p
}

/// Truly random. Nothing should beat this.
pub struct Uniform;

impl Player for Uniform {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        rng.below(usize::from(h.choices())) as u8
    }
}

/// Never reuses any of the last few picks.
pub struct AvoidRecent {
    memory: usize,
}

impl AvoidRecent {
    pub fn new(n: u8) -> Self {
        Self {
            memory: (usize::from(n) / 3).clamp(1, usize::from(n) - 1),
        }
    }
}

impl Player for AvoidRecent {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let recent: Vec<u8> = h.picks().iter().rev().take(self.memory).copied().collect();
        let weights: Vec<f64> = (0..h.choices())
            .map(|v| if recent.contains(&v) { 0.0 } else { 1.0 })
            .collect();
        sample(&weights, rng)
    }
}

/// Tries to use every option about equally often, and rarely repeats.
pub struct Balancer;

impl Player for Balancer {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let mut counts = vec![0.0; usize::from(h.choices())];
        for &p in h.picks() {
            counts[usize::from(p)] += 1.0;
        }
        let low = counts.iter().copied().fold(f64::INFINITY, f64::min);
        let mut weights: Vec<f64> = counts.iter().map(|c| (-1.5 * (c - low)).exp()).collect();
        if let Some(last) = h.last_pick() {
            weights[usize::from(last)] *= 0.15;
        }
        sample(&weights, rng)
    }
}

/// Has favorite numbers (7 and 3 in particular), stays away from the ends,
/// and doesn't like repeating.
pub struct Favorites {
    weights: Vec<f64>,
}

impl Favorites {
    pub fn new(n: u8) -> Self {
        let weights = (1..=n)
            .map(|v| {
                let mut w = 1.0;
                if v % 10 == 7 {
                    w *= 3.0;
                }
                if v % 10 == 3 {
                    w *= 2.0;
                }
                if v % 2 == 1 {
                    w *= 1.3;
                }
                if n > 2 && (v == 1 || v == n) {
                    w *= 0.5;
                }
                w
            })
            .collect();
        Self { weights }
    }
}

impl Player for Favorites {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let mut weights = self.weights.clone();
        if let Some(last) = h.last_pick() {
            weights[usize::from(last)] *= 0.3;
        }
        sample(&weights, rng)
    }
}

/// Usually moves a small step up or down from the last pick.
pub struct Walker;

impl Player for Walker {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let n = i32::from(h.choices());
        let Some(last) = h.last_pick() else {
            return rng.below(n as usize) as u8;
        };
        if !chance(rng, 0.6) {
            return rng.below(n as usize) as u8;
        }
        let step = [1, -1, 2, -2][usize::from(sample(&[0.4, 0.3, 0.15, 0.15], rng))];
        let mut next = i32::from(last) + step;
        if next < 0 || next >= n {
            // Bounce off the ends instead of wrapping.
            next = i32::from(last) - step;
        }
        next.clamp(0, n - 1) as u8
    }
}

/// Repeats a short personal sequence, with the odd slip.
pub struct Looper {
    sequence: Vec<u8>,
    position: usize,
}

impl Looper {
    pub fn new(n: u8, rng: &mut Rng) -> Self {
        let len = (3 + rng.below(4)).min(usize::from(n));
        let mut sequence = Vec::new();
        while sequence.len() < len {
            let v = rng.below(usize::from(n)) as u8;
            if sequence.last() != Some(&v) {
                sequence.push(v);
            }
        }
        Self {
            sequence,
            position: 0,
        }
    }
}

impl Player for Looper {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let v = self.sequence[self.position % self.sequence.len()];
        self.position += 1;
        if chance(rng, 0.15) {
            rng.below(usize::from(h.choices())) as u8
        } else {
            v
        }
    }
}

/// Stays put after getting away with it, and shifts by a personal amount
/// after being caught.
pub struct Reactive {
    shift: u8,
}

impl Reactive {
    pub fn new(n: u8, rng: &mut Rng) -> Self {
        Self {
            shift: 1 + rng.below(usize::from(n) - 1) as u8,
        }
    }
}

impl Player for Reactive {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let n = h.choices();
        let Some(last) = h.last_pick() else {
            return rng.below(usize::from(n)) as u8;
        };
        let caught = h.was_hit(h.len() - 1);
        if caught {
            ((u16::from(last) + u16::from(self.shift)) % u16::from(n)) as u8
        } else if chance(rng, 0.6) {
            last
        } else {
            rng.below(usize::from(n)) as u8
        }
    }
}

/// Stays away from whatever the computer just guessed, and from its own
/// last pick.
pub struct GuessAvoider;

impl Player for GuessAvoider {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let n = h.choices();
        let mut weights = vec![1.0; usize::from(n)];
        if let Some(guess) = h.last_guess() {
            weights[usize::from(guess)] = 0.0;
            if n > 4 {
                weights[usize::from((guess + 1) % n)] = 0.2;
                weights[usize::from((guess + n - 1) % n)] = 0.2;
            }
        }
        if let Some(last) = h.last_pick() {
            if n > 2 {
                weights[usize::from(last)] = 0.0;
            }
        }
        sample(&weights, rng)
    }
}

/// Changes tactics every so often.
pub struct Switcher {
    n: u8,
    current: Box<dyn Player>,
    left: usize,
}

impl Switcher {
    pub fn new(n: u8, rng: &mut Rng) -> Self {
        Self {
            n,
            current: Self::tactic(n, rng),
            left: 10 + rng.below(16),
        }
    }

    fn tactic(n: u8, rng: &mut Rng) -> Box<dyn Player> {
        match rng.below(6) {
            0 => Box::new(AvoidRecent::new(n)),
            1 => Box::new(Balancer),
            2 => Box::new(Favorites::new(n)),
            3 => Box::new(Walker),
            4 => Box::new(Looper::new(n, rng)),
            _ => Box::new(Reactive::new(n, rng)),
        }
    }
}

impl Player for Switcher {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        if self.left == 0 {
            self.current = Self::tactic(self.n, rng);
            self.left = 10 + rng.below(16);
        }
        self.left -= 1;
        self.current.pick(h, rng)
    }
}

/// A blend of the common habits, picked fresh each round. Probably the
/// closest to a typical person.
pub struct Mixed {
    habits: Vec<(f64, Box<dyn Player>)>,
}

impl Mixed {
    pub fn new(n: u8, rng: &mut Rng) -> Self {
        Self {
            habits: vec![
                (0.35, Box::new(AvoidRecent::new(n))),
                (0.2, Box::new(Walker)),
                (0.2, Box::new(Favorites::new(n))),
                (0.15, Box::new(Balancer)),
                (0.1, Box::new(Reactive::new(n, rng))),
            ],
        }
    }
}

impl Player for Mixed {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let weights: Vec<f64> = self.habits.iter().map(|(w, _)| *w).collect();
        let i = usize::from(sample(&weights, rng));
        self.habits[i].1.pick(h, rng)
    }
}

/// For A to Z: types letters next to each other on a QWERTY keyboard.
pub struct Typist;

const ROWS: [&[u8]; 3] = [b"QWERTYUIOP", b"ASDFGHJKL", b"ZXCVBNM"];

impl Player for Typist {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let Some(last) = h.last_pick() else {
            return rng.below(26) as u8;
        };
        if chance(rng, 0.3) {
            return rng.below(26) as u8;
        }
        let letter = b'A' + last;
        for row in ROWS {
            if let Some(i) = row.iter().position(|&c| c == letter) {
                let right = i + 1 < row.len();
                let next = if right && (i == 0 || chance(rng, 0.7)) {
                    row[i + 1]
                } else {
                    row[i - 1]
                };
                return next - b'A';
            }
        }
        rng.below(26) as u8
    }
}
