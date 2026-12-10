use crate::experts::{default_panel, Expert};
use crate::history::History;
use crate::mixer::Mixer;
use crate::rng::Rng;

/// How quickly old mistakes are forgiven when scoring forecasts. Lower values
/// let the reader switch faster when the player changes strategy.
const LOSS_DISCOUNT: f64 = 0.9;
/// How sharply the final blend favours the forecast with the lowest recent
/// loss.
const LEARNING_RATE: f64 = 1.0;
/// Prior weight of the learned mix in the final blend, relative to a single
/// expert's.
const MIX_PRIOR: f64 = 10.0;
/// Floor on a forecast probability when scoring, so one confident miss can't
/// knock a forecast out for good.
const MIN_PROBABILITY: f64 = 1e-3;
/// Turns to wait before naming a leading expert.
const WARM_UP: usize = 3;

/// Blends a panel of experts into a single guess for the next pick.
///
/// Blending happens in two stages. A [`Mixer`] learns how much to trust each
/// expert and combines their forecasts in the log domain, so experts can
/// back each other up. Then the final blend is a weighted average of that
/// mix and every expert on its own, weighted by how well each did over the
/// last few rounds (exponential weights on discounted log-loss). The mix
/// starts with a large head start, but when one expert is plainly reading
/// the player better, as with someone who always reacts the same way to
/// being caught, the reader switches to it within a few rounds instead of
/// waiting for the mixer's weights to catch up.
///
/// The guess for the upcoming turn is fixed as soon as the previous turn is
/// recorded, before the player chooses.
pub struct MindReader {
    history: History,
    experts: Vec<Box<dyn Expert>>,
    forecasts: Vec<Vec<f64>>,
    /// Discounted log-loss of each expert's forecasts.
    losses: Vec<f64>,
    mixer: Mixer,
    mix: Vec<f64>,
    /// Discounted log-loss of the mixer's forecasts.
    mix_loss: f64,
    blend: Vec<f64>,
    guess: u8,
    rng: Rng,
}

impl MindReader {
    pub fn new(choices: u8, seed: u64) -> Self {
        Self::with_experts(choices, seed, default_panel(choices))
    }

    /// A reader with a custom panel. The first expert leads: the mixer starts
    /// out trusting it most.
    pub fn with_experts(choices: u8, seed: u64, experts: Vec<Box<dyn Expert>>) -> Self {
        assert!(choices >= 2, "need at least two choices");
        assert!(!experts.is_empty(), "need at least one expert");
        let n = usize::from(choices);
        let mut reader = Self {
            history: History::new(choices),
            forecasts: vec![vec![0.0; n]; experts.len()],
            losses: vec![0.0; experts.len()],
            mixer: Mixer::new(experts.len(), n),
            mix: vec![0.0; n],
            mix_loss: 0.0,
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
        let index = usize::from(pick);
        for (loss, forecast) in self.losses.iter_mut().zip(&self.forecasts) {
            add_loss(loss, forecast[index]);
        }
        add_loss(&mut self.mix_loss, self.mix[index]);
        self.mixer.update(index);

        let hit = pick == self.guess;
        self.history.record(pick, self.guess);
        for expert in &mut self.experts {
            expert.learn(&self.history);
        }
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
        self.mix.copy_from_slice(self.mixer.mix(&self.forecasts));

        let candidates = std::iter::once((MIX_PRIOR, self.mix_loss, &self.mix)).chain(
            self.losses
                .iter()
                .zip(&self.forecasts)
                .map(|(&loss, forecast)| (1.0, loss, forecast)),
        );
        let best = self.losses.iter().copied().fold(self.mix_loss, f64::min);
        self.blend.fill(0.0);
        let mut total_weight = 0.0;
        for (prior, loss, forecast) in candidates {
            let weight = prior * (-LEARNING_RATE * (loss - best)).exp();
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

/// Discounts a running log-loss and charges it for a forecast that gave the
/// actual pick probability `p`.
fn add_loss(loss: &mut f64, p: f64) {
    *loss = *loss * LOSS_DISCOUNT - p.max(MIN_PROBABILITY).ln();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experts::{ContextModel, View};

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
    fn untrained_reader_breaks_ties_at_random() {
        let openers: Vec<u8> = (0..20)
            .map(|seed| {
                let panel: Vec<Box<dyn Expert>> = vec![Box::new(ContextModel::new(View::Picks, 1))];
                MindReader::with_experts(10, seed, panel).guess()
            })
            .collect();
        assert!(openers.iter().any(|&g| g != openers[0]), "{openers:?}");
    }

    #[test]
    fn same_seed_same_guesses() {
        let mut a = MindReader::new(7, 42);
        let mut b = MindReader::new(7, 42);
        for pick in [0, 3, 3, 6, 1, 2, 5, 4, 0, 1] {
            assert_eq!(a.guess(), b.guess());
            assert_eq!(a.observe(pick), b.observe(pick));
        }
    }

    #[test]
    fn switches_to_an_expert_that_reads_the_player() {
        // Moves up three whenever caught, otherwise stays put. The outcome
        // model learns this from one example; the reader should follow it
        // well before the end of a short game.
        let mut reader = MindReader::new(10, 5);
        let mut pick = 4;
        let mut late_hits = 0;
        for round in 0..30 {
            let hit = reader.observe(pick);
            if round >= 15 && hit {
                late_hits += 1;
            }
            if hit {
                pick = (pick + 3) % 10;
            }
        }
        assert!(late_hits >= 12, "{late_hits} hits in the last 15 rounds");
    }

    #[test]
    fn follows_a_player_who_keys_off_its_guess() {
        // Always picks four above the computer's last guess.
        let mut reader = MindReader::new(10, 11);
        let mut late_hits = 0;
        for round in 0..30 {
            let pick = reader.history().last_guess().map_or(0, |g| (g + 4) % 10);
            if reader.observe(pick) && round >= 10 {
                late_hits += 1;
            }
        }
        assert!(late_hits >= 18, "{late_hits} hits in the last 20 rounds");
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
