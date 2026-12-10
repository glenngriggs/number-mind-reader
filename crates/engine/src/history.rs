/// Everything the reader has seen so far in a game.
///
/// Picks and guesses are stored as zero-based indices (`0..choices`).
#[derive(Debug, Clone)]
pub struct History {
    choices: u8,
    picks: Vec<u8>,
    guesses: Vec<u8>,
    /// Every option, most recently picked first. Options never picked keep
    /// their natural order at the back.
    by_recency: Vec<u8>,
    /// For each turn, where its pick stood in `by_recency` just before.
    recency_ranks: Vec<u8>,
}

impl History {
    pub fn new(choices: u8) -> Self {
        Self {
            choices,
            picks: Vec::new(),
            guesses: Vec::new(),
            by_recency: (0..choices).collect(),
            recency_ranks: Vec::new(),
        }
    }

    pub fn choices(&self) -> u8 {
        self.choices
    }

    /// Number of completed turns.
    pub fn len(&self) -> usize {
        self.picks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.picks.is_empty()
    }

    pub fn picks(&self) -> &[u8] {
        &self.picks
    }

    pub fn guesses(&self) -> &[u8] {
        &self.guesses
    }

    pub fn last_pick(&self) -> Option<u8> {
        self.picks.last().copied()
    }

    pub fn last_guess(&self) -> Option<u8> {
        self.guesses.last().copied()
    }

    /// Whether the reader guessed turn `turn` correctly.
    pub fn was_hit(&self, turn: usize) -> bool {
        self.picks[turn] == self.guesses[turn]
    }

    /// How far the player moved from their previous pick on `turn`,
    /// counted upwards and wrapping around.
    pub fn step(&self, turn: usize) -> Option<u8> {
        let previous = *self.picks.get(turn.checked_sub(1)?)?;
        Some(self.offset(previous, self.picks[turn]))
    }

    /// How far the player's pick on `turn` was from the reader's guess on the
    /// turn before, which the player saw just before choosing.
    pub fn bot_offset(&self, turn: usize) -> Option<u8> {
        let shown = *self.guesses.get(turn.checked_sub(1)?)?;
        Some(self.offset(shown, self.picks[turn]))
    }

    /// Every option ordered from most to least recently picked. Options
    /// never picked come last, lowest first.
    pub fn by_recency(&self) -> &[u8] {
        &self.by_recency
    }

    /// How many other options had been picked more recently than the pick
    /// on `turn`, at the time it was made. Zero means a repeat.
    pub fn recency_rank(&self, turn: usize) -> u8 {
        self.recency_ranks[turn]
    }

    pub(crate) fn record(&mut self, pick: u8, guess: u8) {
        debug_assert!(pick < self.choices && guess < self.choices);
        self.picks.push(pick);
        self.guesses.push(guess);
        let rank = self
            .by_recency
            .iter()
            .position(|&v| v == pick)
            .expect("every option is in the recency list");
        self.recency_ranks.push(rank as u8);
        self.by_recency[..=rank].rotate_right(1);
    }

    fn offset(&self, from: u8, to: u8) -> u8 {
        let n = u16::from(self.choices);
        ((u16::from(to) + n - u16::from(from)) % n) as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_wrap_around() {
        let mut h = History::new(10);
        h.record(8, 0);
        h.record(1, 0);
        assert_eq!(h.step(0), None);
        assert_eq!(h.step(1), Some(3));
    }

    #[test]
    fn recency_ranks_count_more_recent_options() {
        let mut h = History::new(4);
        for pick in [2, 0, 2, 2, 3] {
            h.record(pick, 0);
        }
        let ranks: Vec<u8> = (0..h.len()).map(|t| h.recency_rank(t)).collect();
        assert_eq!(ranks, [2, 1, 1, 0, 3]);
        assert_eq!(h.by_recency(), [3, 2, 0, 1]);
    }

    #[test]
    fn bot_offset_uses_previous_guess() {
        let mut h = History::new(5);
        h.record(0, 4);
        h.record(1, 2);
        assert_eq!(h.bot_offset(0), None);
        assert_eq!(h.bot_offset(1), Some(2));
    }
}
