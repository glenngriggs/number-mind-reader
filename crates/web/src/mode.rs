//! The game modes offered in the menu. The engine only deals with choices
//! `1..=n`; a mode decides how those choices are labelled and typed.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    LeftRight,
    Numbers(u8),
    Letters,
}

impl Mode {
    pub const DEFAULT: Mode = Mode::Numbers(10);

    /// Reads a mode from the value of an `<option>` in the menu.
    pub fn parse(value: &str) -> Option<Mode> {
        match value {
            "left-right" => Some(Mode::LeftRight),
            "letters" => Some(Mode::Letters),
            number => number
                .parse()
                .ok()
                .filter(|n| (mind_reader::MIN_CHOICES..=mind_reader::MAX_CHOICES).contains(n))
                .map(Mode::Numbers),
        }
    }

    pub fn choices(self) -> u8 {
        match self {
            Mode::LeftRight => 2,
            Mode::Numbers(n) => n,
            Mode::Letters => 26,
        }
    }

    /// Label for a one-based choice, as shown on its button.
    pub fn label(self, choice: u8) -> String {
        match self {
            Mode::LeftRight if choice == 1 => "Left".to_string(),
            Mode::LeftRight => "Right".to_string(),
            Mode::Numbers(_) => choice.to_string(),
            Mode::Letters => char::from(b'A' + choice - 1).to_string(),
        }
    }

    /// One line saying what happened in a round.
    pub fn describe_round(self, pick: u8, guess: u8) -> String {
        let caught = if pick == guess { " Got you." } else { "" };
        match self {
            // "Guessed right" would read as "guessed correctly", so say "called".
            Mode::LeftRight => format!(
                "You went {}. The computer called {}.{caught}",
                self.label(pick).to_lowercase(),
                self.label(guess).to_lowercase()
            ),
            _ => format!(
                "You picked {}. The computer guessed {}.{caught}",
                self.label(pick),
                self.label(guess)
            ),
        }
    }

    /// The first rule on the page, which depends on the mode.
    pub fn how_to_pick(self) -> String {
        match self {
            Mode::LeftRight => {
                "Each round, pick left or right. Click a button or use the arrow keys.".to_string()
            }
            Mode::Letters => {
                "Each round, pick a letter. Click it, or type it on your keyboard.".to_string()
            }
            Mode::Numbers(10) => "Each round, pick a number from 1 to 10. Click it, or type it on your keyboard (0 is 10).".to_string(),
            Mode::Numbers(n) => format!(
                "Each round, pick a number from 1 to {n}. Click it, or type it on your keyboard."
            ),
        }
    }

    /// Buttons for big modes are drawn smaller.
    pub fn is_dense(self) -> bool {
        self.choices() > 30
    }

    /// Columns for the button grid, chosen so the rows come out even.
    pub fn columns(self) -> u8 {
        let n = self.choices();
        let widest = match n {
            0..=12 => 5,
            13..=30 => 7,
            _ => 10,
        };
        n.div_ceil(n.div_ceil(widest))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_menu_values() {
        assert_eq!(Mode::parse("10"), Some(Mode::Numbers(10)));
        assert_eq!(Mode::parse("100"), Some(Mode::Numbers(100)));
        assert_eq!(Mode::parse("left-right"), Some(Mode::LeftRight));
        assert_eq!(Mode::parse("letters"), Some(Mode::Letters));
        assert_eq!(Mode::parse("1"), None);
        assert_eq!(Mode::parse("200"), None);
        assert_eq!(Mode::parse("x"), None);
    }

    #[test]
    fn labels() {
        assert_eq!(Mode::LeftRight.label(1), "Left");
        assert_eq!(Mode::Letters.label(1), "A");
        assert_eq!(Mode::Letters.label(26), "Z");
        assert_eq!(Mode::Numbers(100).label(42), "42");
    }

    #[test]
    fn round_descriptions() {
        assert_eq!(
            Mode::LeftRight.describe_round(1, 2),
            "You went left. The computer called right."
        );
        assert_eq!(
            Mode::Numbers(10).describe_round(7, 7),
            "You picked 7. The computer guessed 7. Got you."
        );
    }

    #[test]
    fn grid_rows_are_balanced() {
        let columns = |n| Mode::Numbers(n).columns();
        assert_eq!(columns(2), 2);
        assert_eq!(columns(3), 3);
        assert_eq!(columns(5), 5);
        assert_eq!(columns(10), 5);
        assert_eq!(columns(20), 7);
        assert_eq!(columns(100), 10);
        assert_eq!(Mode::Letters.columns(), 7);
    }
}
