//! A learned model of the player's habits.
//!
//! [`Habits`] is a conditional logit (softmax) choice model, the standard
//! tool for modelling how people choose between options. Every option gets a
//! handful of features describing it in the current situation ("it was the
//! last pick", "it is one above the last pick", "it hasn't been picked in a
//! while", "it is what the computer just guessed", ...). The chance of each
//! option is proportional to `exp(weights · features)`.
//!
//! Because the weights are shared by every option, the model needs only a
//! few rounds to learn a habit such as "never repeats" or "usually moves one
//! up", where a table of counts per number would need many more. The same
//! goes for taste in numbers: each option is also described by where it sits
//! on the board (even or odd, high or low, near an end or in the middle), so
//! a liking for even numbers or for the edges is one weight to learn, not ten
//! separate counts. Nothing about which numbers people like is assumed up
//! front; it is all learned from the player.
//!
//! The weights are learned online with a Newton-style (Laplace / Kalman)
//! update, which learns much faster from a handful of rounds than plain
//! gradient steps.

use crate::experts::Expert;
use crate::history::History;

/// What the model knows about one option in the current situation.
///
/// The variants index the feature vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Feature {
    /// The option is the last pick.
    Repeat,
    /// How often the option appears among the four picks before the last.
    Recent,
    /// The option is one above the last pick.
    UpOne,
    /// The option is one below the last pick.
    DownOne,
    /// How far the option is from the last pick, beyond a step of one, as a
    /// fraction of the board.
    Distance,
    /// The option is the computer's last guess.
    Guess,
    /// The option is next to the computer's last guess.
    NearGuess,
    /// Log of how often the option has been picked lately.
    Popular,
    /// Log of how many turns since the option was last picked.
    Overdue,
    /// The option is an even number (counting from one).
    Even,
    /// How high up the board the option is, from -1/2 at the bottom to 1/2
    /// at the top.
    High,
    /// How close the option is to either end of the board rather than the
    /// middle, from -1/3 in the middle to 2/3 at the ends.
    Edge,
    /// Whether the option is on the same side of the middle as the last pick
    /// (positive) or the other side (negative), stronger further out.
    Side,
    /// The option's letter is the key to the right of the last letter.
    KeyRight,
    /// The option's letter is the key to the left of the last letter.
    KeyLeft,
}

/// Number of [`Feature`]s.
const FEATURES: usize = Feature::KeyLeft as usize + 1;

type Vector = [f64; FEATURES];
type Matrix = [[f64; FEATURES]; FEATURES];

/// Weights before any data, from what people are known to do when they try
/// to be random: they avoid repeating themselves, or any of their last few
/// picks, and tend to stay near their last pick. Everything else, including
/// any taste for particular numbers, starts neutral and is learned from the
/// player.
const INITIAL_WEIGHTS: [(Feature, f64); 3] = [
    (Feature::Repeat, -0.4),
    (Feature::Recent, -0.3),
    (Feature::Distance, -1.0),
];
/// Confidence in the initial weights, as a precision (inverse variance).
const PRIOR_PRECISION: f64 = 2.0;
/// Old evidence fades by this factor each round, so the model can follow a
/// player who changes habits.
const FORGETTING: f64 = 0.97;
/// Weights are kept within this range so a streak can't make the model
/// absurdly confident.
const MAX_WEIGHT: f64 = 6.0;
/// Memory for the "popular" counts.
const POPULAR_DECAY: f64 = 0.95;
/// Pseudo-count added to every option when computing popularity.
const POPULAR_SMOOTHING: f64 = 0.5;

/// A board with this many options is played with the letters A to Z.
const LETTERS: usize = 26;
/// Letter rows of a QWERTY keyboard.
const KEYBOARD_ROWS: [&[u8]; 3] = [b"QWERTYUIOP", b"ASDFGHJKL", b"ZXCVBNM"];

/// Everything about one decision point that the features need, computed once
/// and shared by all options.
struct Situation {
    last: Option<usize>,
    earlier: Vec<usize>,
    guess: Option<usize>,
    popular: Vec<f64>,
    overdue: Vec<f64>,
}

impl Situation {
    /// The situation right before turn `turn`, using only earlier turns.
    fn before(h: &History, turn: usize) -> Self {
        let n = usize::from(h.choices());
        let picks = &h.picks()[..turn];

        let mut popular = vec![POPULAR_SMOOTHING; n];
        let mut last_seen = vec![None; n];
        let mut weight = 1.0;
        for (t, &p) in picks.iter().enumerate().rev() {
            let p = usize::from(p);
            popular[p] += weight;
            last_seen[p].get_or_insert(t);
            weight *= POPULAR_DECAY;
        }
        let total: f64 = popular.iter().sum();
        popular.iter_mut().for_each(|c| *c = (*c / total).ln());
        // Never-picked options count as last picked just before the game.
        let overdue = last_seen
            .iter()
            .map(|seen| (seen.map_or(turn + 1, |t| turn - t) as f64).ln())
            .collect();

        Self {
            last: picks.last().map(|&p| usize::from(p)),
            earlier: picks
                .iter()
                .rev()
                .skip(1)
                .take(4)
                .map(|&p| usize::from(p))
                .collect(),
            guess: turn.checked_sub(1).map(|t| usize::from(h.guesses()[t])),
            popular,
            overdue,
        }
    }
}

/// Learns which habits the player has, as weights on simple features of
/// each option.
///
/// The model learns as it goes, so it must be shown every pick through
/// [`Expert::learn`], as [`MindReader`](crate::MindReader) does.
#[derive(Debug, Clone)]
pub struct Habits {
    choices: usize,
    weights: Vector,
    /// Inverse covariance of the weights.
    precision: Matrix,
}

impl Habits {
    pub fn new(choices: u8) -> Self {
        let mut weights = [0.0; FEATURES];
        for (feature, w) in INITIAL_WEIGHTS {
            weights[feature as usize] = w;
        }
        Self {
            choices: usize::from(choices),
            weights,
            precision: diagonal(PRIOR_PRECISION),
        }
    }

    fn features(&self, s: &Situation, v: usize) -> Vector {
        use Feature::*;
        let n = self.choices;
        let mut f = [0.0; FEATURES];
        let mut set = |feature: Feature, value: f64| f[feature as usize] = value;
        let flag = |b: bool| if b { 1.0 } else { 0.0 };

        set(Popular, s.popular[v]);
        set(Overdue, s.overdue[v]);
        set(Recent, s.earlier.iter().filter(|&&p| p == v).count() as f64);
        // Where an option sits on the board, from -1/2 to 1/2.
        let height = |v: usize| v as f64 / (n - 1) as f64 - 0.5;
        set(Even, flag(v % 2 == 1));
        set(High, height(v));
        set(Edge, 4.0 * height(v) * height(v) - 1.0 / 3.0);
        if let Some(g) = s.guess {
            set(Guess, flag(g == v));
            set(NearGuess, flag(g.abs_diff(v) == 1));
        }
        if let Some(last) = s.last {
            set(Repeat, flag(last == v));
            set(Side, 4.0 * height(v) * height(last));
            set(UpOne, flag(v == last + 1));
            set(DownOne, flag(v + 1 == last));
            set(
                Distance,
                last.abs_diff(v).saturating_sub(1) as f64 / n as f64,
            );
            if n == LETTERS {
                set(KeyRight, flag(key_neighbor(last, 1) == Some(v)));
                set(KeyLeft, flag(key_neighbor(last, -1) == Some(v)));
            }
        }
        f
    }

    /// The features of every option, and the model's probability for each.
    fn evaluate(&self, s: &Situation) -> (Vec<Vector>, Vec<f64>) {
        let features: Vec<Vector> = (0..self.choices).map(|v| self.features(s, v)).collect();
        let mut p: Vec<f64> = features.iter().map(|f| dot(f, &self.weights)).collect();
        softmax(&mut p);
        (features, p)
    }
}

impl Expert for Habits {
    fn name(&self) -> String {
        "Your habits".to_string()
    }

    fn forecast(&self, h: &History, out: &mut [f64]) {
        let (_, p) = self.evaluate(&Situation::before(h, h.len()));
        out.copy_from_slice(&p);
    }

    /// One Newton step on the newest pick. The precision matrix accumulates
    /// the Fisher information of every pick so far (fading old ones), so
    /// each step is scaled by how sure the model already is about each
    /// weight.
    fn learn(&mut self, h: &History) {
        let Some(turn) = h.len().checked_sub(1) else {
            return;
        };
        let (features, p) = self.evaluate(&Situation::before(h, turn));

        let mut mean = [0.0; FEATURES];
        for (pv, f) in p.iter().zip(&features) {
            for (m, x) in mean.iter_mut().zip(f) {
                *m += pv * x;
            }
        }
        // Gradient of the log-likelihood of the actual pick: the features
        // that were picked minus the ones the model expected.
        let picked = &features[usize::from(h.picks()[turn])];
        let gradient: Vector = std::array::from_fn(|k| picked[k] - mean[k]);

        for (i, row) in self.precision.iter_mut().enumerate() {
            for cell in row.iter_mut() {
                *cell *= FORGETTING;
            }
            // Fade towards the prior rather than towards nothing.
            row[i] += (1.0 - FORGETTING) * PRIOR_PRECISION;
        }
        // Add this pick's Fisher information, the covariance of the features
        // under the model: E[f fᵀ] - mean meanᵀ. Most features are zero for
        // most options, so only the non-zero ones are visited.
        let mut active = [0; FEATURES];
        for (pv, f) in p.iter().zip(&features) {
            let mut count = 0;
            for (k, &x) in f.iter().enumerate() {
                if x != 0.0 {
                    active[count] = k;
                    count += 1;
                }
            }
            for &i in &active[..count] {
                let scaled = pv * f[i];
                for &j in &active[..count] {
                    self.precision[i][j] += scaled * f[j];
                }
            }
        }
        for (row, &mi) in self.precision.iter_mut().zip(&mean) {
            for (cell, &mj) in row.iter_mut().zip(&mean) {
                *cell -= mi * mj;
            }
        }

        let step = solve(&self.precision, &gradient);
        for (w, s) in self.weights.iter_mut().zip(step) {
            *w = (*w + s).clamp(-MAX_WEIGHT, MAX_WEIGHT);
        }
    }
}

fn dot(a: &Vector, b: &Vector) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn diagonal(value: f64) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { value } else { 0.0 }))
}

/// Turns scores into probabilities in place.
fn softmax(scores: &mut [f64]) {
    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    for s in scores.iter_mut() {
        *s = (*s - top).exp();
        total += *s;
    }
    scores.iter_mut().for_each(|s| *s /= total);
}

/// Solves `a x = b` for a symmetric positive definite `a`, by Cholesky
/// factorisation.
fn solve(a: &Matrix, b: &Vector) -> Vector {
    let mut l = [[0.0; FEATURES]; FEATURES];
    for i in 0..FEATURES {
        for j in 0..=i {
            let sum = a[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            l[i][j] = if i == j {
                sum.max(1e-12).sqrt()
            } else {
                sum / l[j][j]
            };
        }
    }
    let mut y = [0.0; FEATURES];
    for i in 0..FEATURES {
        y[i] = (b[i] - (0..i).map(|k| l[i][k] * y[k]).sum::<f64>()) / l[i][i];
    }
    let mut x = [0.0; FEATURES];
    for i in (0..FEATURES).rev() {
        x[i] = (y[i] - (i + 1..FEATURES).map(|k| l[k][i] * x[k]).sum::<f64>()) / l[i][i];
    }
    x
}

/// The letter `offset` keys to the side of `letter` on the same keyboard row.
fn key_neighbor(letter: usize, offset: isize) -> Option<usize> {
    let key = b'A' + u8::try_from(letter).ok()?;
    KEYBOARD_ROWS.iter().find_map(|row| {
        let i = row.iter().position(|&c| c == key)?;
        let j = i.checked_add_signed(offset)?;
        row.get(j).map(|&c| usize::from(c - b'A'))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn play(choices: u8, picks: &[u8]) -> Vec<f64> {
        let mut h = History::new(choices);
        let mut habits = Habits::new(choices);
        for &p in picks {
            h.record(p, 0);
            habits.learn(&h);
        }
        let mut out = vec![0.0; usize::from(choices)];
        habits.forecast(&h, &mut out);
        let sum: f64 = out.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9);
        out
    }

    fn argmax(v: &[f64]) -> usize {
        (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap()
    }

    #[test]
    fn opens_without_a_favourite() {
        let out = play(10, &[]);
        assert!(out.iter().all(|&p| (p - 0.1).abs() < 1e-12), "{out:?}");
    }

    #[test]
    fn learns_to_move_up_one() {
        let picks: Vec<u8> = (0..23).map(|i| (i % 10) as u8).collect();
        assert_eq!(argmax(&play(10, &picks)), 3);
    }

    #[test]
    fn learns_to_avoid_repeats() {
        let picks: Vec<u8> = (0..40).map(|i| (i * 7 % 10) as u8).collect();
        let out = play(10, &picks);
        let last = usize::from(*picks.last().unwrap());
        assert!(out[last] < 0.05, "{out:?}");
    }

    #[test]
    fn learns_a_taste_for_even_numbers() {
        // 2, 4, 6, 8 and 10 in a shuffled order, zero-based.
        let picks: Vec<u8> = (0..30).map(|i| [3, 9, 1, 7, 5, 9, 3, 1][i % 8]).collect();
        let out = play(10, &picks);
        let even: f64 = out.iter().skip(1).step_by(2).sum();
        assert!(even > 0.7, "{out:?}");
    }

    #[test]
    fn learns_a_favourite_side_with_two_options() {
        // Nearly always right.
        let picks: Vec<u8> = (0..32)
            .map(|i| [1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1][i % 16])
            .collect();
        let out = play(2, &picks);
        assert!(out[1] > 0.6, "{out:?}");
    }

    #[test]
    fn learns_to_switch_sides() {
        // Low half, high half, low half, ... never the same number twice.
        let picks: Vec<u8> = (0..31)
            .map(|i| [1, 7, 3, 5, 0, 9, 4, 6, 2, 8][i % 10])
            .collect();
        let out = play(10, &picks);
        // The last pick was low, so the next should be high.
        assert!(picks[30] < 5);
        let high: f64 = out[5..].iter().sum();
        assert!(high > 0.7, "{out:?}");
    }

    #[test]
    fn learns_to_balance() {
        // Works through every option before using any of them again.
        let picks: Vec<u8> = (0..36)
            .map(|i| [3, 8, 1, 6, 0, 5, 9, 2, 7, 4][i % 10])
            .collect();
        let out = play(10, &picks);
        // 9 and 2 have gone longest without being picked.
        assert!([9, 2].contains(&argmax(&out)), "{out:?}");
    }

    #[test]
    fn solves_linear_systems() {
        let mut a = diagonal(1.0);
        a[0][0] = 4.0;
        a[0][1] = 2.0;
        a[1][0] = 2.0;
        a[1][1] = 3.0;
        let mut b = [0.0; FEATURES];
        b[0] = 2.0;
        b[1] = 1.0;
        let x = solve(&a, &b);
        assert!((x[0] - 0.5).abs() < 1e-12 && x[1].abs() < 1e-12, "{x:?}");
    }

    #[test]
    fn keyboard_neighbors() {
        let (q, w, x, z) = (16, 22, 23, 25);
        assert_eq!(key_neighbor(q, 1), Some(w));
        assert_eq!(key_neighbor(q, -1), None);
        assert_eq!(key_neighbor(z, -1), None);
        assert_eq!(key_neighbor(z, 1), Some(x));
    }
}
