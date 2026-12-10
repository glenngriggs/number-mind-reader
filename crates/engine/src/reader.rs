use crate::experts::{default_panel, Expert};
use crate::history::History;
use crate::rng::Rng;

/// How quickly old mistakes are forgiven. Lower values let the reader switch
/// to a new expert faster when the player changes strategy.
const LOSS_DISCOUNT: f64 = 0.9;
/// Learning rate for the exponential weights.
const LEARNING_RATE: f64 = 1.0;
/// Floor on a forecast probability when scoring, so one confident miss can't
/// knock an expert out for good.
const MIN_PROBABILITY: f64 = 1e-3;
/// Turns to wait before naming a leading expert.
const WARM_UP: usize = 3;

/// Blends a panel of experts into a single guess for the next pick.
///
/// The guess for the upcoming turn is fixed as soon as the previous turn is
/// recorded, before the player chooses.
pub struct MindReader {
    history: History,
    experts: Vec<Box<dyn Expert>>,
    losses: Vec<f64>,
    forecasts: Vec<Vec<f64>>,
    blend: Vec<f64>,
    guess: u8,
    rng: Rng,
}

impl MindReader {
    pub fn new(choices: u8, seed: u64) -> Self {
        Self::with_experts(choices, seed, default_panel())
    }

    pub fn with_experts(choices: u8, seed: u64, experts: Vec<Box<dyn Expert>>) -> Self {
        assert!(choices >= 2, "need at least two choices");
        assert!(!experts.is_empty(), "need at least one expert");
        let n = usize::from(choices);
        let mut reader = Self {
            history: History::new(choices),
            losses: vec![0.0; experts.len()],
            forecasts: vec![vec![0.0; n]; experts.len()],
            blend: vec![0.0; n],
            experts,
            guess: 0,
            rng: Rng::new(seed),
        };
        reader.prepare_next_guess();
        reader
    }

    pub fn choices(&self) -> u8 {
        self.history.choices()
    }

    pub fn history(&self) -> &History {
        &self.history
    }

    /// The reader's committed guess (zero-based) for the upcoming turn.
    pub fn guess(&self) -> u8 {
        self.guess
    }

    /// The blended probability of each pick for the upcoming turn.
    pub fn blend(&self) -> &[f64] {
        &self.blend
    }

    /// Records the player's actual pick (zero-based) and returns whether the
    /// reader had guessed it.
    pub fn observe(&mut self, pick: u8) -> bool {
        assert!(pick < self.choices(), "pick out of range");
        for (loss, forecast) in self.losses.iter_mut().zip(&self.forecasts) {
            let p = forecast[usize::from(pick)].max(MIN_PROBABILITY);
            *loss = *loss * LOSS_DISCOUNT - p.ln();
        }
        let hit = pick == self.guess;
        self.history.record(pick, self.guess);
        self.prepare_next_guess();
        hit
    }

    /// Name of the expert that has done best recently, once there is enough
    /// history to say.
    pub fn leader(&self) -> Option<String> {
        if self.history.len() < WARM_UP {
            return None;
        }
        let best =
            (0..self.experts.len()).min_by(|&a, &b| self.losses[a].total_cmp(&self.losses[b]))?;
        Some(self.experts[best].name())
    }

    fn prepare_next_guess(&mut self) {
        for (expert, forecast) in self.experts.iter().zip(&mut self.forecasts) {
            expert.forecast(&self.history, forecast);
        }

        let best = self.losses.iter().copied().fold(f64::INFINITY, f64::min);
        self.blend.fill(0.0);
        let mut total_weight = 0.0;
        for (loss, forecast) in self.losses.iter().zip(&self.forecasts) {
            let weight = (-LEARNING_RATE * (loss - best)).exp();
            total_weight += weight;
            for (b, p) in self.blend.iter_mut().zip(forecast) {
                *b += weight * p;
            }
        }
        self.blend.iter_mut().for_each(|b| *b /= total_weight);

        self.guess = self.most_likely();
    }

    /// Picks the most likely value, breaking ties at random so that an
    /// untrained reader doesn't always open with the same number.
    fn most_likely(&mut self) -> u8 {
        let top = self.blend.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let tied: Vec<usize> = (0..self.blend.len())
            .filter(|&i| top - self.blend[i] < 1e-9)
            .collect();
        tied[self.rng.below(tied.len())] as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blend_is_a_distribution() {
        let mut reader = MindReader::new(10, 1);
        for pick in [3, 1, 4, 1, 5, 9, 2, 6] {
            reader.observe(pick);
            let sum: f64 = reader.blend().iter().sum();
            assert!((sum - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn learns_a_constant_player_quickly() {
        let mut reader = MindReader::new(10, 3);
        for _ in 0..5 {
            reader.observe(7);
        }
        assert_eq!(reader.guess(), 7);
    }

    #[test]
    fn leader_waits_for_warm_up() {
        let mut reader = MindReader::new(4, 9);
        assert!(reader.leader().is_none());
        for pick in [0, 1, 2] {
            reader.observe(pick);
        }
        assert!(reader.leader().is_some());
    }
}
