//! A second set of simulated players with habits that are deliberately
//! different from the ones in `players.rs`. It was written to check the
//! predictor for overfitting, so a change should help on both sets.
//! Picks are zero-based (`0..n`).

use mind_reader::{History, Rng};

use crate::players::{Factory, Player};

pub fn roster() -> Vec<(&'static str, Factory)> {
    vec![
        ("random", |_, _| Box::new(Uniform)),
        ("even-lover", |n, _| Box::new(EvenLover::new(n))),
        ("edge-seeker", |n, _| Box::new(EdgeSeeker::new(n))),
        ("hi-lo-alt", |_, rng| {
            Box::new(HiLo {
                high: chance(rng, 0.5),
            })
        }),
        ("mirror", |_, _| Box::new(Mirror)),
        ("drifter", |n, rng| Box::new(Drifter::new(n, rng))),
        ("dates", |n, rng| Box::new(Dates::new(n, rng))),
        ("pairs", |_, _| Box::new(Pairs { pending: None })),
        ("guess-follow", |n, rng| {
            Box::new(GuessFollow {
                k: 1 + rng.below(usize::from(n) - 1) as u8,
            })
        }),
        ("tiring", |_, _| Box::new(Tiring)),
        ("perm-cycler", |n, rng| Box::new(PermCycler::new(n, rng))),
        ("new-mix", |n, rng| Box::new(NewMix::new(n, rng))),
    ]
}

fn unit(rng: &mut Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

fn chance(rng: &mut Rng, p: f64) -> bool {
    unit(rng) < p
}

fn sample(weights: &[f64], rng: &mut Rng) -> u8 {
    let total: f64 = weights.iter().sum();
    let mut x = unit(rng) * total;
    for (i, w) in weights.iter().enumerate() {
        if x < *w {
            return i as u8;
        }
        x -= w;
    }
    (weights.len() - 1) as u8
}

fn uniform(h: &History, rng: &mut Rng) -> u8 {
    rng.below(usize::from(h.choices())) as u8
}

/// Control: truly random.
pub struct Uniform;
impl Player for Uniform {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        uniform(h, rng)
    }
}

/// Likes even numbers (1-based), otherwise random; mild dislike of repeats.
pub struct EvenLover {
    weights: Vec<f64>,
}
impl EvenLover {
    fn new(n: u8) -> Self {
        Self {
            weights: (1..=n)
                .map(|v| if v % 2 == 0 { 2.5 } else { 1.0 })
                .collect(),
        }
    }
}
impl Player for EvenLover {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let mut w = self.weights.clone();
        if let Some(l) = h.last_pick() {
            w[usize::from(l)] *= 0.6;
        }
        sample(&w, rng)
    }
}

/// Avoids the middle: weight grows with distance from the centre.
pub struct EdgeSeeker {
    weights: Vec<f64>,
}
impl EdgeSeeker {
    fn new(n: u8) -> Self {
        let c = (f64::from(n) - 1.0) / 2.0;
        let weights = (0..n)
            .map(|v| {
                let d = (f64::from(v) - c).abs() / c.max(0.5);
                0.15 + d * d
            })
            .collect();
        Self { weights }
    }
}
impl Player for EdgeSeeker {
    fn pick(&mut self, _h: &History, rng: &mut Rng) -> u8 {
        sample(&self.weights, rng)
    }
}

/// Alternates between the low half and the high half, random inside a half.
pub struct HiLo {
    high: bool,
}
impl Player for HiLo {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let n = usize::from(h.choices());
        if chance(rng, 0.85) {
            self.high = !self.high;
        }
        let half = n / 2;
        if self.high {
            (half + rng.below(n - half)) as u8
        } else {
            rng.below(half.max(1)) as u8
        }
    }
}

/// Mirrors the last pick around the centre (v -> n+1-v), with noise.
pub struct Mirror;
impl Player for Mirror {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let n = h.choices();
        match h.last_pick() {
            Some(l) if chance(rng, 0.6) => n - 1 - l,
            _ => uniform(h, rng),
        }
    }
}

/// A slowly drifting "comfort zone" with noisy picks around it.
pub struct Drifter {
    centre: f64,
    vel: f64,
}
impl Drifter {
    fn new(n: u8, rng: &mut Rng) -> Self {
        Self {
            centre: unit(rng) * f64::from(n),
            vel: 0.0,
        }
    }
}
impl Player for Drifter {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let n = f64::from(h.choices());
        self.vel = 0.8 * self.vel + (unit(rng) - 0.5) * 0.08 * n.max(4.0);
        self.centre = (self.centre + self.vel).rem_euclid(n);
        let spread = (n / 8.0).max(0.6);
        let noise = (unit(rng) + unit(rng) + unit(rng) - 1.5) * 2.0 * spread;
        ((self.centre + noise).round().rem_euclid(n)) as u8
    }
}

/// Uses numbers from personal dates (birthday digits, day, month, year bits).
pub struct Dates {
    set: Vec<u8>,
}
impl Dates {
    fn new(n: u8, rng: &mut Rng) -> Self {
        let day = 1 + rng.below(28) as u32;
        let month = 1 + rng.below(12) as u32;
        let year = 1960 + rng.below(50) as u32;
        let raw: Vec<u32> = if n <= 10 {
            format!("{day:02}{month:02}{year}")
                .bytes()
                .map(|b| u32::from(b - b'0'))
                .collect()
        } else {
            vec![
                day,
                month,
                year % 100,
                year % 100 / 10,
                day + month,
                year % 10,
                2 * day,
            ]
        };
        let n32 = u32::from(n);
        // Map to 1..=n (0 -> n, e.g. 10 on a 1..10 pad), then to zero-based.
        let set = raw
            .into_iter()
            .map(|v| ((v + n32 - 1) % n32) as u8)
            .collect();
        Self { set }
    }
}
impl Player for Dates {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        if chance(rng, 0.75) {
            self.set[rng.below(self.set.len())]
        } else {
            uniform(h, rng)
        }
    }
}

/// Picks in pairs: 3,3,8,8,1,1 ...
pub struct Pairs {
    pending: Option<u8>,
}
impl Player for Pairs {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        match self.pending.take() {
            Some(v) if chance(rng, 0.85) => v,
            _ => {
                let mut v = uniform(h, rng);
                if Some(v) == h.last_pick() && h.choices() > 2 {
                    v = uniform(h, rng);
                }
                self.pending = Some(v);
                v
            }
        }
    }
}

/// Takes the computer's last shown guess and adds a personal offset.
pub struct GuessFollow {
    k: u8,
}
impl Player for GuessFollow {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let n = h.choices();
        match h.last_guess() {
            Some(g) if chance(rng, 0.7) => {
                ((u16::from(g) + u16::from(self.k)) % u16::from(n)) as u8
            }
            _ => uniform(h, rng),
        }
    }
}

/// Starts fairly random, gets lazier: repeats recent picks more as the game goes on.
pub struct Tiring;
impl Player for Tiring {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let t = h.len() as f64;
        let p = (t / 50.0).min(0.75);
        if h.len() >= 3 && chance(rng, p) {
            let picks = h.picks();
            picks[picks.len() - 1 - rng.below(3)]
        } else {
            uniform(h, rng)
        }
    }
}

/// Works through every number in a personal scrambled order, then again.
pub struct PermCycler {
    order: Vec<u8>,
    i: usize,
}
impl PermCycler {
    fn new(n: u8, rng: &mut Rng) -> Self {
        let mut order: Vec<u8> = (0..n).collect();
        for i in (1..order.len()).rev() {
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        Self {
            order,
            i: rng.below(usize::from(n)),
        }
    }
}
impl Player for PermCycler {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        if chance(rng, 0.1) {
            return uniform(h, rng);
        }
        if chance(rng, 0.05) {
            self.i += 1; // skip one
        }
        let v = self.order[self.i % self.order.len()];
        self.i += 1;
        v
    }
}

/// Blend of the new habits, chosen fresh each round.
pub struct NewMix {
    habits: Vec<(f64, Box<dyn Player>)>,
}
impl NewMix {
    fn new(n: u8, rng: &mut Rng) -> Self {
        Self {
            habits: vec![
                (1.0, Box::new(EvenLover::new(n)) as Box<dyn Player>),
                (1.0, Box::new(Mirror)),
                (1.0, Box::new(Pairs { pending: None })),
                (
                    1.0,
                    Box::new(GuessFollow {
                        k: 1 + rng.below(usize::from(n) - 1) as u8,
                    }),
                ),
                (1.0, Box::new(Dates::new(n, rng))),
                (1.0, Box::new(Uniform)),
            ],
        }
    }
}
impl Player for NewMix {
    fn pick(&mut self, h: &History, rng: &mut Rng) -> u8 {
        let w: Vec<f64> = self.habits.iter().map(|(w, _)| *w).collect();
        let i = usize::from(sample(&w, rng));
        self.habits[i].1.pick(h, rng)
    }
}
