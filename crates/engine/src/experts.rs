use crate::habits::Habits;
use crate::history::History;

/// Something that can forecast the player's next pick.
pub trait Expert {
    /// Short human-readable description, shown in the UI.
    fn name(&self) -> String;

    /// Writes a probability distribution over the next pick into `out`.
    ///
    /// `out` has one slot per choice and the values must sum to 1.
    fn forecast(&self, history: &History, out: &mut [f64]);

    /// Called after each new pick has been added to `history`, before the
    /// next forecast. Experts that learn as they go update themselves here.
    fn learn(&mut self, _history: &History) {}
}

/// A way of looking at the game history.
///
/// Each view turns every past turn into a symbol (used to build contexts) and
/// a target value (what gets predicted), and knows how to turn a predicted
/// target back into an actual pick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    /// The numbers themselves.
    Picks,
    /// The jump from one pick to the next.
    Steps,
    /// The jump from one pick to the next, together with whether the reader
    /// guessed that turn right. Generalises Shannon's win/lose states.
    Reactions,
    /// The jump from one pick to the next, in the context of whether the
    /// reader guessed the turn before it. This is the heart of Shannon's
    /// machine: people tend to stick with what worked and change after being
    /// caught. The context is only "hit" or "miss", so a reaction is learned
    /// from a single example.
    Outcomes,
    /// The distance between a pick and the reader's previous guess, which the
    /// player saw right before choosing.
    GuessOffsets,
}

impl View {
    fn symbol(self, h: &History, turn: usize) -> Option<u32> {
        match self {
            View::Picks => Some(u32::from(h.picks()[turn])),
            View::Steps => h.step(turn).map(u32::from),
            View::Reactions => {
                let step = u32::from(h.step(turn)?);
                let hit = u32::from(h.was_hit(turn));
                Some(hit * u32::from(h.choices()) + step)
            }
            View::Outcomes => Some(u32::from(h.was_hit(turn))),
            View::GuessOffsets => h.bot_offset(turn).map(u32::from),
        }
    }

    fn target(self, h: &History, turn: usize) -> Option<u8> {
        match self {
            View::Picks => Some(h.picks()[turn]),
            View::Steps | View::Reactions | View::Outcomes => h.step(turn),
            View::GuessOffsets => h.bot_offset(turn),
        }
    }

    /// Maps a predicted target value onto the pick it implies for the next
    /// turn. Every view maps targets to picks one-to-one.
    fn resolve(self, h: &History, value: u8) -> Option<u8> {
        let base = match self {
            View::Picks => 0,
            View::Steps | View::Reactions | View::Outcomes => h.last_pick()?,
            View::GuessOffsets => h.last_guess()?,
        };
        Some(((u16::from(base) + u16::from(value)) % u16::from(h.choices())) as u8)
    }
}

/// Recent occurrences count a little more than old ones.
const RECENCY_DECAY: f64 = 0.97;
/// Pseudo-count per option for the context-free (order zero) counts, so
/// unseen outcomes keep some probability. See [`prior_strength`].
const SMOOTHING: f64 = 0.4;
/// Boards bigger than this get less smoothing per option.
const SMOOTHING_BOARD: f64 = 10.0;
/// How many rounds the short-memory counts look back.
const RECENT_ROUNDS: usize = 6;
/// How much evidence a longer context needs before it outweighs the shorter
/// one it extends, in (decayed) occurrences.
const BACKOFF: f64 = 0.5;

/// A variable-order context model over one [`View`].
///
/// Finds every earlier place in the game where the last few symbols
/// appeared, and counts what came next. Contexts of every length up to
/// `order` are blended from the shortest up, in the spirit of PPM and
/// interpolated smoothing: each longer context starts from the forecast of
/// the shorter one and moves away from it as its own evidence builds up. A
/// context seen once only nudges the forecast, one seen many times
/// dominates, and one never seen before changes nothing. Order zero just
/// counts how often each target value shows up.
#[derive(Debug, Clone)]
pub struct ContextModel {
    view: View,
    order: usize,
    window: Option<usize>,
}

impl ContextModel {
    /// Looks at up to `order` previous symbols, over the whole game.
    pub fn new(view: View, order: usize) -> Self {
        Self {
            view,
            order,
            window: None,
        }
    }

    /// Only learns from the last `rounds` turns, so it can pick up a habit
    /// the player has only just started (or drop one they have stopped)
    /// within a few rounds.
    pub fn within(self, rounds: usize) -> Self {
        Self {
            window: Some(rounds),
            ..self
        }
    }

    /// Decayed counts of what followed the current context, for every
    /// context length from 0 to `order` (fewer early in the game).
    fn counts(&self, h: &History) -> Vec<Vec<f64>> {
        let now = h.len();
        // The current context, most recent symbol first. Stops early if the
        // view has no symbol for a turn (the first offset, say).
        let context: Vec<u32> = (1..=self.order)
            .map_while(|back| self.view.symbol(h, now.checked_sub(back)?))
            .collect();

        let mut counts = vec![vec![0.0; usize::from(h.choices())]; context.len() + 1];
        let first = self.window.map_or(0, |w| now.saturating_sub(w));
        let mut weight = 1.0;
        for turn in (first..now).rev() {
            if let Some(target) = self.view.target(h, turn) {
                // How many of the symbols before `turn` match the context.
                let matched = context
                    .iter()
                    .enumerate()
                    .take_while(|&(i, &symbol)| {
                        turn.checked_sub(i + 1)
                            .is_some_and(|t| self.view.symbol(h, t) == Some(symbol))
                    })
                    .count();
                for row in &mut counts[..=matched] {
                    row[usize::from(target)] += weight;
                }
            }
            weight *= RECENCY_DECAY;
        }
        counts
    }
}

impl Expert for ContextModel {
    fn name(&self) -> String {
        let name = match (self.view, self.order) {
            (View::Picks, 0) => "Your favorite picks",
            (View::Picks, 1) => "Which pick follows which",
            (View::Picks, _) => "Patterns in your picks",
            // With no context, outcomes and reactions are plain step counts.
            (View::Steps | View::Reactions | View::Outcomes, 0) => "How far you jump",
            (View::Steps, _) => "Patterns in how far you jump",
            (View::Reactions, _) => "How you react to hits and misses",
            (View::Outcomes, _) => "Whether you were just caught",
            (View::GuessOffsets, 0) => "How you react to the computer's guess",
            (View::GuessOffsets, _) => "Patterns in how you react to the computer's guess",
        };
        match self.window {
            Some(_) => format!("{name} lately"),
            None => name.to_string(),
        }
    }

    fn forecast(&self, h: &History, out: &mut [f64]) {
        let n = out.len();
        let mut blend = vec![1.0 / n as f64; n];
        for (k, row) in self.counts(h).iter().enumerate() {
            let strength = if k == 0 { prior_strength(n) } else { BACKOFF };
            let total = row.iter().sum::<f64>() + strength;
            for (b, count) in blend.iter_mut().zip(row) {
                *b = (count + strength * *b) / total;
            }
        }
        for (value, p) in blend.iter().enumerate() {
            let Some(pick) = self.view.resolve(h, value as u8) else {
                return fill_uniform(out);
            };
            out[usize::from(pick)] = *p;
        }
    }
}

/// Bets on numbers the player has not used in a while.
///
/// People trying to look random tend to avoid repeats and work their way
/// through every option, which makes "overdue" numbers a good bet.
#[derive(Debug, Clone)]
pub struct Staleness {
    exponent: f64,
}

impl Staleness {
    pub fn new(exponent: f64) -> Self {
        Self { exponent }
    }
}

impl Expert for Staleness {
    fn name(&self) -> String {
        if self.exponent > 1.0 {
            "Your most overdue pick".to_string()
        } else {
            "Picks you haven't made lately".to_string()
        }
    }

    fn forecast(&self, h: &History, out: &mut [f64]) {
        let now = h.len();
        if now == 0 {
            return fill_uniform(out);
        }
        // Turns since each option was last picked, counting never-picked
        // options as picked just before the game started.
        out.fill((now + 1) as f64);
        for (turn, &p) in h.picks().iter().enumerate() {
            out[usize::from(p)] = (now - turn) as f64;
        }
        out.iter_mut()
            .for_each(|gap| *gap = gap.powf(self.exponent));
        normalize(out);
    }
}

/// Bets on numbers the player has used least so far.
///
/// People asked to be random tend to even things out, so options they have
/// neglected become more likely as the game goes on.
#[derive(Debug, Clone)]
pub struct Underused {
    strength: f64,
}

impl Underused {
    /// `strength` is how much each extra use of an option counts against it,
    /// in log-odds.
    pub fn new(strength: f64) -> Self {
        Self { strength }
    }
}

impl Expert for Underused {
    fn name(&self) -> String {
        "Picks you've used least".to_string()
    }

    fn forecast(&self, h: &History, out: &mut [f64]) {
        out.fill(0.0);
        for &p in h.picks() {
            out[usize::from(p)] += 1.0;
        }
        let fewest = out.iter().copied().fold(f64::INFINITY, f64::min);
        for slot in out.iter_mut() {
            *slot = (-self.strength * (*slot - fewest)).exp();
        }
        normalize(out);
    }
}

/// How quickly old evidence about a cycle's period fades.
const CYCLE_DECAY: f64 = 0.9;
/// Pseudo-observations at chance level, so a period needs real evidence
/// before it is trusted.
const CYCLE_PRIOR: f64 = 2.0;

/// Looks for a sequence the player keeps repeating.
///
/// For every period up to `max_period` it measures how often a pick matched
/// the pick that many turns earlier (recent turns counting more), then bets
/// on the best period continuing. Unlike a context model this survives the
/// odd slip, since one wrong pick only breaks one comparison per period.
#[derive(Debug, Clone)]
pub struct Cycle {
    max_period: usize,
}

impl Cycle {
    pub fn new(max_period: usize) -> Self {
        Self { max_period }
    }

    /// How often, with recent turns weighted up, a pick repeated the pick
    /// `period` turns before it, shrunk towards `chance`.
    fn repeat_rate(picks: &[u8], period: usize, chance: f64) -> f64 {
        let (mut repeats, mut trials, mut weight) = (0.0, 0.0, 1.0);
        for t in (period..picks.len()).rev() {
            if picks[t] == picks[t - period] {
                repeats += weight;
            }
            trials += weight;
            weight *= CYCLE_DECAY;
        }
        (repeats + CYCLE_PRIOR * chance) / (trials + CYCLE_PRIOR)
    }
}

impl Expert for Cycle {
    fn name(&self) -> String {
        "Repeating sequences".to_string()
    }

    fn forecast(&self, h: &History, out: &mut [f64]) {
        let picks = h.picks();
        let n = out.len() as f64;
        let best = (2..=self.max_period.min(picks.len()))
            .map(|period| (Self::repeat_rate(picks, period, 1.0 / n), period))
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let Some((rate, period)) = best else {
            return fill_uniform(out);
        };
        // Below chance there is nothing to bet on; spread evenly instead.
        let rate = rate.max(1.0 / n);
        out.fill((1.0 - rate) / (n - 1.0));
        out[usize::from(picks[picks.len() - period])] = rate;
    }
}

/// The default panel of experts, lead expert first.
///
/// The habit model leads: it covers the general tendencies (a taste for
/// certain numbers, avoiding repeats, small moves, dodging the computer's
/// guess) and learns them within a few rounds. The others catch what it
/// can't, or catch it faster:
///
/// - plain counts of the player's favourite picks and favourite moves, over
///   the whole game and over the last few rounds, which lock onto any fixed
///   bias, however arbitrary;
/// - a fixed offset from the computer's last guess, and a fixed reaction to
///   being caught or getting away with it;
/// - the urge to use every option equally often. The most overdue pick is a
///   sharp bet that needs no learning and is hard to beat against people who
///   cycle through every option;
/// - personal loops, repeating sequences, and patterns in the player's moves
///   and in how they react to hits and misses.
///
/// The context models blend every context length up to their order, so one
/// model per view covers the shorter contexts too.
pub(crate) fn default_panel(choices: u8) -> Vec<Box<dyn Expert>> {
    vec![
        Box::new(Habits::new(choices)),
        Box::new(ContextModel::new(View::Picks, 0).within(RECENT_ROUNDS)),
        Box::new(ContextModel::new(View::Picks, 0)),
        Box::new(ContextModel::new(View::Steps, 0).within(RECENT_ROUNDS)),
        Box::new(ContextModel::new(View::Steps, 0)),
        Box::new(ContextModel::new(View::GuessOffsets, 0)),
        Box::new(ContextModel::new(View::GuessOffsets, 1)),
        Box::new(ContextModel::new(View::Outcomes, 1)),
        Box::new(Staleness::new(1.0)),
        Box::new(Staleness::new(3.0)),
        Box::new(Underused::new(1.0)),
        Box::new(Cycle::new(8)),
        Box::new(ContextModel::new(View::Picks, 1)),
        Box::new(ContextModel::new(View::Picks, 4)),
        Box::new(ContextModel::new(View::Steps, 3)),
        Box::new(ContextModel::new(View::Reactions, 2)),
    ]
}

/// Total pseudo-count of the context-free counts on a board of `n` options.
///
/// Up to [`SMOOTHING_BOARD`] options it is [`SMOOTHING`] per option. Beyond
/// that it only grows with the square root of the board size, otherwise a
/// player's favourites on a big board would stay buried under the
/// pseudo-counts of the many options they never touch.
fn prior_strength(n: usize) -> f64 {
    let n = n as f64;
    SMOOTHING * n * (SMOOTHING_BOARD / n).min(1.0).sqrt()
}

fn fill_uniform(out: &mut [f64]) {
    let p = 1.0 / out.len() as f64;
    out.fill(p);
}

fn normalize(out: &mut [f64]) {
    let total: f64 = out.iter().sum();
    if total > 0.0 {
        out.iter_mut().for_each(|v| *v /= total);
    } else {
        fill_uniform(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn history(choices: u8, picks: &[u8]) -> History {
        let mut h = History::new(choices);
        for &p in picks {
            h.record(p, 0);
        }
        h
    }

    fn forecast(expert: &dyn Expert, h: &History) -> Vec<f64> {
        let mut out = vec![0.0; usize::from(h.choices())];
        expert.forecast(h, &mut out);
        let sum: f64 = out.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "forecast sums to {sum}");
        out
    }

    fn argmax(v: &[f64]) -> usize {
        (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap()
    }

    #[test]
    fn every_expert_forecasts_with_no_history() {
        for choices in [2, 7, 10, 26, 100] {
            let h = History::new(choices);
            for expert in default_panel(choices) {
                forecast(expert.as_ref(), &h);
            }
        }
    }

    #[test]
    fn context_models_are_uniform_with_no_history() {
        let h = History::new(7);
        let views = [
            View::Picks,
            View::Steps,
            View::Reactions,
            View::Outcomes,
            View::GuessOffsets,
        ];
        for view in views {
            let out = forecast(&ContextModel::new(view, 3), &h);
            assert!(out.iter().all(|&p| (p - 1.0 / 7.0).abs() < 1e-9));
        }
    }

    #[test]
    fn short_contexts_back_off_to_shorter_ones() {
        // The context "4" has never been followed by anything, so the
        // model falls back on plain frequency, where 1 leads.
        let h = history(10, &[1, 2, 1, 3, 1, 4]);
        let model = ContextModel::new(View::Picks, 2);
        assert_eq!(argmax(&forecast(&model, &h)), 1);
    }

    #[test]
    fn longer_contexts_win_once_seen() {
        // After 1, the player went to 2, 3 and 4 in turn; after 3 then 1, to 4.
        let h = history(10, &[3, 1, 4, 1, 2, 1, 3, 1]);
        let model = ContextModel::new(View::Picks, 2);
        assert_eq!(argmax(&forecast(&model, &h)), 4);
    }

    #[test]
    fn pattern_model_finds_repeating_sequence() {
        let h = history(10, &[2, 5, 9, 2, 5, 9, 2, 5]);
        let model = ContextModel::new(View::Picks, 2);
        assert_eq!(argmax(&forecast(&model, &h)), 9);
    }

    #[test]
    fn outcome_model_learns_what_happens_after_a_hit() {
        // Moves up two after being caught, stays put otherwise.
        let mut h = History::new(5);
        for (pick, guess) in [(1, 1), (3, 0), (3, 3), (0, 0), (2, 4), (2, 2)] {
            h.record(pick, guess);
        }
        let model = ContextModel::new(View::Outcomes, 1);
        assert_eq!(argmax(&forecast(&model, &h)), 4);
    }

    #[test]
    fn outcome_steps_wrap_past_the_top() {
        // Always caught, always moves up three on a board of five.
        let mut h = History::new(5);
        for pick in [1, 4, 2, 0, 3] {
            h.record(pick, pick);
        }
        let model = ContextModel::new(View::Outcomes, 1);
        assert_eq!(argmax(&forecast(&model, &h)), 1);
    }

    #[test]
    fn guess_offset_model_follows_the_computer() {
        // Always picks two above the computer's last guess.
        let mut h = History::new(10);
        for (pick, guess) in [(4, 3), (5, 7), (9, 6), (8, 1)] {
            h.record(pick, guess);
        }
        let model = ContextModel::new(View::GuessOffsets, 1);
        assert_eq!(argmax(&forecast(&model, &h)), 3);
    }

    #[test]
    fn step_model_follows_counting() {
        let h = history(10, &[0, 1, 2, 3, 4, 5]);
        let model = ContextModel::new(View::Steps, 0);
        assert_eq!(argmax(&forecast(&model, &h)), 6);
    }

    #[test]
    fn step_model_wraps_past_the_top() {
        // Up two, then up three, around a board of five.
        let h = history(5, &[1, 3, 1, 3, 1]);
        let model = ContextModel::new(View::Steps, 1);
        assert_eq!(argmax(&forecast(&model, &h)), 3);
    }

    #[test]
    fn reaction_model_learns_what_follows_a_miss() {
        // Never caught, and always moves up one after getting away with it.
        let mut h = History::new(6);
        for pick in [0, 1, 2, 3, 4] {
            h.record(pick, 5);
        }
        let model = ContextModel::new(View::Reactions, 1);
        assert_eq!(argmax(&forecast(&model, &h)), 5);
    }

    #[test]
    fn window_ignores_old_turns() {
        let h = history(3, &[0, 0, 0, 0, 0, 0, 2, 2]);
        let recent = ContextModel::new(View::Picks, 0).within(2);
        let whole = ContextModel::new(View::Picks, 0);
        assert_eq!(argmax(&forecast(&recent, &h)), 2);
        assert_eq!(argmax(&forecast(&whole, &h)), 0);
    }

    #[test]
    fn big_boards_get_less_smoothing_per_option() {
        assert!((prior_strength(5) - 5.0 * SMOOTHING).abs() < 1e-12);
        assert!((prior_strength(10) - 10.0 * SMOOTHING).abs() < 1e-12);
        let per_option = |n: usize| prior_strength(n) / n as f64;
        assert!(per_option(100) < per_option(20));
        assert!(per_option(20) < SMOOTHING);
    }

    #[test]
    fn a_favourite_shows_up_quickly_on_a_big_board() {
        // Three picks of 42 among a few others on a board of 100.
        let h = history(100, &[42, 7, 42, 13, 42]);
        let out = forecast(&ContextModel::new(View::Picks, 0), &h);
        assert_eq!(argmax(&out), 42);
        assert!(out[42] > 0.1, "{}", out[42]);
    }

    #[test]
    fn staleness_prefers_unused_numbers() {
        let h = history(4, &[0, 1, 2, 0, 1, 2]);
        let out = forecast(&Staleness::new(1.0), &h);
        assert_eq!(argmax(&out), 3);
    }

    #[test]
    fn underused_prefers_the_least_used_pick() {
        let h = history(3, &[0, 0, 1, 1, 1, 2, 0]);
        assert_eq!(argmax(&forecast(&Underused::new(1.0), &h)), 2);
    }

    #[test]
    fn cycle_survives_a_slip() {
        let h = history(10, &[4, 8, 1, 4, 8, 1, 4, 9, 1, 4, 8]);
        let out = forecast(&Cycle::new(8), &h);
        assert_eq!(argmax(&out), 1);
        assert!(out[1] > 0.5, "{out:?}");
    }

    #[test]
    fn cycle_is_uniform_on_a_fresh_game() {
        let h = history(3, &[2]);
        let out = forecast(&Cycle::new(8), &h);
        assert!(out.iter().all(|&p| (p - 1.0 / 3.0).abs() < 1e-9));
    }

    #[test]
    fn names_are_unique() {
        for choices in [2, 10, 26, 100] {
            let names: Vec<String> = default_panel(choices).iter().map(|e| e.name()).collect();
            let mut sorted = names.clone();
            sorted.sort();
            sorted.dedup();
            assert_eq!(sorted.len(), names.len(), "{names:?}");
        }
    }

    #[test]
    fn names_are_plain_phrases() {
        // Names follow "Best predictor right now:" in the game, so they
        // should read as plain words: no numbers or bracketed details.
        for expert in default_panel(10) {
            let name = expert.name();
            assert!(
                name.chars().all(|c| c.is_alphabetic() || " '".contains(c)),
                "{name}"
            );
        }
        assert_eq!(
            ContextModel::new(View::Picks, 0).within(6).name(),
            "Your favorite picks lately"
        );
    }
}
