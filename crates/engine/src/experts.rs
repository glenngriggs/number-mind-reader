use crate::history::History;

/// Something that can forecast the player's next pick.
pub trait Expert {
    /// Short human-readable description, shown in the UI.
    fn name(&self) -> String;

    /// Writes a probability distribution over the next pick into `out`.
    ///
    /// `out` has one slot per choice and the values must sum to 1.
    fn forecast(&self, history: &History, out: &mut [f64]);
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
            View::GuessOffsets => h.bot_offset(turn).map(u32::from),
        }
    }

    fn target(self, h: &History, turn: usize) -> Option<u8> {
        match self {
            View::Picks => Some(h.picks()[turn]),
            View::Steps | View::Reactions => h.step(turn),
            View::GuessOffsets => h.bot_offset(turn),
        }
    }

    /// Maps a predicted target value onto the pick it implies for the next
    /// turn. Every view maps targets to picks one-to-one.
    fn resolve(self, h: &History, value: u8) -> Option<u8> {
        let base = match self {
            View::Picks => 0,
            View::Steps | View::Reactions => h.last_pick()?,
            View::GuessOffsets => h.last_guess()?,
        };
        Some(((u16::from(base) + u16::from(value)) % u16::from(h.choices())) as u8)
    }
}

/// Recent occurrences count a little more than old ones.
const RECENCY_DECAY: f64 = 0.97;
/// Additive smoothing so unseen outcomes keep some probability.
const SMOOTHING: f64 = 0.4;

/// A variable-order context model over one [`View`].
///
/// Looks at the last `order` symbols, finds every earlier place in the game
/// where the same context appeared, and counts what came next. Order zero
/// just counts how often each target value shows up.
#[derive(Debug, Clone)]
pub struct ContextModel {
    view: View,
    order: usize,
    window: Option<usize>,
}

impl ContextModel {
    /// `window` limits how many recent turns are searched. `None` means the
    /// whole game.
    pub fn new(view: View, order: usize, window: Option<usize>) -> Self {
        Self {
            view,
            order,
            window,
        }
    }

    fn counts(&self, h: &History) -> Option<Vec<f64>> {
        let now = h.len();
        let context = (now.checked_sub(self.order)?..now)
            .map(|t| self.view.symbol(h, t))
            .collect::<Option<Vec<_>>>()?;

        let mut counts = vec![0.0; usize::from(h.choices())];
        let first = self
            .window
            .map_or(0, |w| now.saturating_sub(w))
            .max(self.order);

        for turn in first..now {
            let Some(target) = self.view.target(h, turn) else {
                continue;
            };
            let matches = context
                .iter()
                .enumerate()
                .all(|(i, &s)| self.view.symbol(h, turn - self.order + i) == Some(s));
            if matches {
                counts[usize::from(target)] += RECENCY_DECAY.powi((now - 1 - turn) as i32);
            }
        }
        Some(counts)
    }
}

impl Expert for ContextModel {
    fn name(&self) -> String {
        let subject = match (self.view, self.order) {
            (View::Picks, 0) => "Favorite picks",
            (View::Picks, _) => "Pick patterns",
            (View::Steps, 0) => "How far you move",
            (View::Steps, _) => "Movement patterns",
            (View::Reactions, _) => "How you react to hits and misses",
            (View::GuessOffsets, _) => "How you react to the computer's guess",
        };
        let plural = |k: usize, word: &str| {
            if k == 1 {
                format!("last {word}")
            } else {
                format!("last {k} {word}s")
            }
        };
        let mut details = Vec::new();
        if self.order > 0 {
            let unit = match self.view {
                View::Picks | View::Steps => "pick",
                View::Reactions | View::GuessOffsets => "round",
            };
            details.push(plural(self.order, unit));
        }
        if let Some(w) = self.window {
            details.push(plural(w, "round"));
        }
        if details.is_empty() {
            subject.to_string()
        } else {
            format!("{subject} ({})", details.join(", "))
        }
    }

    fn forecast(&self, h: &History, out: &mut [f64]) {
        let Some(counts) = self.counts(h) else {
            return fill_uniform(out);
        };
        let total: f64 = counts.iter().sum::<f64>() + SMOOTHING * out.len() as f64;
        for (value, count) in counts.iter().enumerate() {
            let Some(pick) = self.view.resolve(h, value as u8) else {
                return fill_uniform(out);
            };
            out[usize::from(pick)] = (count + SMOOTHING) / total;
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
            "Most overdue pick".to_string()
        } else {
            "Picks you haven't made lately".to_string()
        }
    }

    fn forecast(&self, h: &History, out: &mut [f64]) {
        let now = h.len();
        if now == 0 {
            return fill_uniform(out);
        }
        for (value, slot) in out.iter_mut().enumerate() {
            let last_seen = h.picks().iter().rposition(|&p| usize::from(p) == value);
            let gap = last_seen.map_or(now + 1, |t| now - t);
            *slot = (gap as f64).powf(self.exponent);
        }
        normalize(out);
    }
}

/// The default panel of experts.
pub(crate) fn default_panel() -> Vec<Box<dyn Expert>> {
    let mut panel: Vec<Box<dyn Expert>> = vec![
        Box::new(ContextModel::new(View::Picks, 0, Some(6))),
        Box::new(ContextModel::new(View::Picks, 0, None)),
        Box::new(ContextModel::new(View::Steps, 0, Some(6))),
        Box::new(ContextModel::new(View::Steps, 0, None)),
        Box::new(ContextModel::new(View::GuessOffsets, 0, None)),
        Box::new(ContextModel::new(View::GuessOffsets, 1, None)),
        Box::new(Staleness::new(1.0)),
        Box::new(Staleness::new(3.0)),
    ];
    for order in 1..=4 {
        panel.push(Box::new(ContextModel::new(View::Picks, order, None)));
    }
    for order in 1..=3 {
        panel.push(Box::new(ContextModel::new(View::Steps, order, None)));
    }
    for order in 1..=2 {
        panel.push(Box::new(ContextModel::new(View::Reactions, order, None)));
    }
    panel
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
    fn every_expert_is_uniform_with_no_history() {
        let h = History::new(7);
        for expert in default_panel() {
            let out = forecast(expert.as_ref(), &h);
            assert!(out.iter().all(|&p| (p - 1.0 / 7.0).abs() < 1e-9));
        }
    }

    #[test]
    fn pattern_model_finds_repeating_sequence() {
        let h = history(10, &[2, 5, 9, 2, 5, 9, 2, 5]);
        let model = ContextModel::new(View::Picks, 2, None);
        assert_eq!(argmax(&forecast(&model, &h)), 9);
    }

    #[test]
    fn step_model_follows_counting() {
        let h = history(10, &[0, 1, 2, 3, 4, 5]);
        let model = ContextModel::new(View::Steps, 0, None);
        assert_eq!(argmax(&forecast(&model, &h)), 6);
    }

    #[test]
    fn step_model_wraps_past_the_top() {
        let h = history(5, &[1, 3, 0, 2, 4]);
        let model = ContextModel::new(View::Steps, 1, None);
        assert_eq!(argmax(&forecast(&model, &h)), 1);
    }

    #[test]
    fn staleness_prefers_unused_numbers() {
        let h = history(4, &[0, 1, 2, 0, 1, 2]);
        let out = forecast(&Staleness::new(1.0), &h);
        assert_eq!(argmax(&out), 3);
    }

    #[test]
    fn window_ignores_old_turns() {
        let h = history(3, &[0, 0, 0, 0, 0, 0, 2, 2]);
        let recent = ContextModel::new(View::Picks, 0, Some(2));
        let whole = ContextModel::new(View::Picks, 0, None);
        assert_eq!(argmax(&forecast(&recent, &h)), 2);
        assert_eq!(argmax(&forecast(&whole, &h)), 0);
    }

    #[test]
    fn names_are_unique() {
        let names: Vec<String> = default_panel().iter().map(|e| e.name()).collect();
        let mut sorted = names.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "{names:?}");
    }
}
