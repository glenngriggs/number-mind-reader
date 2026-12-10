//! Combines several forecasts into one.
//!
//! The mixer works in the log domain: each expert's forecast is turned into
//! log-probabilities, these are added up with one weight per expert, and the
//! result is normalised again (a softmax). This is the multi-symbol version
//! of the logistic mixing used by PAQ-style compressors. Compared with a
//! plain weighted average it can
//!
//! * combine evidence: two experts that each mildly favour the same pick make
//!   it much more likely, and an expert that rules a pick out can veto it;
//! * sharpen a timid expert or flatten an overconfident one, because weights
//!   are not tied to sum to one;
//! * learn that an expert is reliably wrong, through a negative weight.
//!
//! The first expert is the lead: the mix starts out as its forecast, only
//! lightly tilted by the others, because a game is too short to learn every
//! weight from nothing. Weights are then learned online by gradient descent
//! on log-loss, with AdaGrad step sizes: every weight starts out moving
//! quickly and slows down as it collects evidence. Experts that have nothing
//! to say (a uniform forecast) produce a zero gradient, so they neither gain
//! nor lose weight while they wait for enough history.

/// Step size for the weight updates.
const LEARNING_RATE: f64 = 0.05;
/// Starting value of each weight's running sum of squared gradients. Keeps the
/// first few steps from being too large when there is very little evidence.
const GRADIENT_PRIOR: f64 = 10.0;
/// Probabilities are floored at this before taking logs, so one expert can't
/// rule a pick out completely.
const MIN_PROBABILITY: f64 = 1e-3;
/// Starting weight of the lead expert.
const LEAD_WEIGHT: f64 = 1.0;
/// Starting weight shared out among all experts, on top of the lead's.
const SHARED_WEIGHT: f64 = 0.5;

/// Online log-linear mixture of a fixed number of forecasts.
#[derive(Debug, Clone)]
pub(crate) struct Mixer {
    weights: Vec<f64>,
    squared_gradients: Vec<f64>,
    /// Centred log-probabilities of the forecasts last passed to [`Mixer::mix`].
    inputs: Vec<Vec<f64>>,
    blend: Vec<f64>,
}

impl Mixer {
    /// A mixer for `experts` forecasts over `choices` options, the first of
    /// which leads.
    pub(crate) fn new(experts: usize, choices: usize) -> Self {
        let mut weights = vec![SHARED_WEIGHT / experts as f64; experts];
        weights[0] += LEAD_WEIGHT;
        Self {
            weights,
            squared_gradients: vec![GRADIENT_PRIOR; experts],
            inputs: vec![vec![0.0; choices]; experts],
            blend: vec![1.0 / choices as f64; choices],
        }
    }

    /// Blends one forecast per expert and returns the combined distribution.
    pub(crate) fn mix(&mut self, forecasts: &[Vec<f64>]) -> &[f64] {
        debug_assert_eq!(forecasts.len(), self.weights.len());
        self.blend.fill(0.0);
        for ((forecast, input), weight) in forecasts.iter().zip(&mut self.inputs).zip(&self.weights)
        {
            log_centred(forecast, input);
            for (b, s) in self.blend.iter_mut().zip(input.iter()) {
                *b += weight * s;
            }
        }
        softmax(&mut self.blend);
        &self.blend
    }

    /// Learns from the actual `pick` after a call to [`Mixer::mix`].
    pub(crate) fn update(&mut self, pick: usize) {
        for ((input, weight), squared) in self
            .inputs
            .iter()
            .zip(&mut self.weights)
            .zip(&mut self.squared_gradients)
        {
            // Derivative of log blend[pick] with respect to this weight: how
            // much more the expert backed the actual pick than it backed the
            // blend's own expectation.
            let expected: f64 = input.iter().zip(&self.blend).map(|(s, b)| s * b).sum();
            let gradient = input[pick] - expected;
            *squared += gradient * gradient;
            *weight += LEARNING_RATE * gradient / squared.sqrt();
        }
    }

    /// The current mixing weight of each expert.
    #[cfg(test)]
    pub(crate) fn weights(&self) -> &[f64] {
        &self.weights
    }
}

/// Writes the log of each probability, shifted so the values average to
/// zero. The shift doesn't change the blend but keeps the numbers small and
/// makes a uniform forecast all zeros.
fn log_centred(probabilities: &[f64], out: &mut [f64]) {
    for (o, p) in out.iter_mut().zip(probabilities) {
        *o = p.max(MIN_PROBABILITY).ln();
    }
    let mean = out.iter().sum::<f64>() / out.len() as f64;
    out.iter_mut().for_each(|o| *o -= mean);
}

/// Turns log-weights into a probability distribution, in place.
fn softmax(values: &mut [f64]) {
    let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    for v in values.iter_mut() {
        *v = (*v - top).exp();
        total += *v;
    }
    values.iter_mut().for_each(|v| *v /= total);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform(n: usize) -> Vec<f64> {
        vec![1.0 / n as f64; n]
    }

    fn argmax(v: &[f64]) -> usize {
        (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap()
    }

    fn peaked(n: usize, at: usize, p: f64) -> Vec<f64> {
        let rest = (1.0 - p) / (n - 1) as f64;
        (0..n).map(|i| if i == at { p } else { rest }).collect()
    }

    #[test]
    fn blend_is_a_distribution() {
        let mut mixer = Mixer::new(2, 4);
        let blend = mixer.mix(&[peaked(4, 1, 0.7), vec![0.0, 0.5, 0.25, 0.25]]);
        assert!((blend.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(blend.iter().all(|&p| p > 0.0));
    }

    #[test]
    fn starts_out_following_the_lead() {
        let mut mixer = Mixer::new(3, 5);
        let blend = mixer.mix(&[peaked(5, 2, 0.4), uniform(5), uniform(5)]);
        assert_eq!(argmax(blend), 2);
        let blend = mixer.mix(&[peaked(5, 2, 0.4), peaked(5, 4, 0.4), uniform(5)]);
        assert_eq!(argmax(blend), 2);
    }

    #[test]
    fn agreeing_experts_reinforce_each_other() {
        let mut mixer = Mixer::new(2, 5);
        let forecast = peaked(5, 3, 0.4);
        let blend = mixer.mix(&[forecast.clone(), forecast]);
        assert!(blend[3] > 0.4, "{blend:?}");
    }

    #[test]
    fn trusts_the_expert_that_is_right() {
        let mut mixer = Mixer::new(3, 6);
        let start = mixer.weights().to_vec();
        for round in 0..30 {
            let actual = round % 6;
            mixer.mix(&[
                uniform(6),
                peaked(6, actual, 0.5),
                peaked(6, (actual + 2) % 6, 0.5),
            ]);
            mixer.update(actual);
        }
        let w = mixer.weights().to_vec();
        assert!(w[1] > 2.0 * start[1], "{w:?}");
        assert!(w[2] < start[2] / 2.0, "{w:?}");
        // A uniform forecast carries no information, so its weight never moves.
        assert!((w[0] - start[0]).abs() < 1e-12, "{w:?}");
        let blend = mixer.mix(&[uniform(6), peaked(6, 4, 0.5), peaked(6, 0, 0.5)]);
        assert!(blend[4] > 2.0 * blend[0], "{blend:?}");
    }
}
