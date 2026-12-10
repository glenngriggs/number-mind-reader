/// Everything the reader has seen so far in a game.
///
/// Picks and guesses are stored as zero-based indices (`0..choices`).
#[derive(Debug, Clone)]
pub struct History {
    choices: u8,
    picks: Vec<u8>,
    guesses: Vec<u8>,
}

impl History {
    pub fn new(choices: u8) -> Self {
        Self {
            choices,
            picks: Vec::new(),
            guesses: Vec::new(),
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

    pub(crate) fn record(&mut self, pick: u8, guess: u8) {
        debug_assert!(pick < self.choices && guess < self.choices);
        self.picks.push(pick);
        self.guesses.push(guess);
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
    fn bot_offset_uses_previous_guess() {
        let mut h = History::new(5);
        h.record(0, 4);
        h.record(1, 2);
        assert_eq!(h.bot_offset(0), None);
        assert_eq!(h.bot_offset(1), Some(2));
    }
}
