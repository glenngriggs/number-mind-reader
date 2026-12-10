//! Turns key presses into picks.
//!
//! Most modes map one key to one choice. When numbers go past 10 the player
//! may need two or three digits, so digits are collected until the number
//! can't get any longer, Enter is pressed, or the player pauses.

use crate::mode::Mode;

/// How long to wait after the last digit before using what was typed.
const PAUSE_MS: f64 = 900.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyResult {
    /// The key wasn't for us.
    Ignored,
    /// The key was used but no pick is ready yet.
    Pending,
    Pick(u8),
}

#[derive(Debug, Default)]
pub struct Keys {
    typed: u32,
    typed_at: f64,
}

impl Keys {
    /// The number being typed, if any.
    pub fn pending(&self) -> Option<u8> {
        u8::try_from(self.typed).ok().filter(|&n| n > 0)
    }

    pub fn clear(&mut self) {
        self.typed = 0;
    }

    pub fn press(&mut self, mode: Mode, key: &str, now: f64) -> KeyResult {
        match mode {
            Mode::LeftRight => match key {
                "ArrowLeft" => KeyResult::Pick(1),
                "ArrowRight" => KeyResult::Pick(2),
                _ => KeyResult::Ignored,
            },
            Mode::Letters => match key.as_bytes() {
                [c] if c.is_ascii_alphabetic() => {
                    KeyResult::Pick(c.to_ascii_uppercase() - b'A' + 1)
                }
                _ => KeyResult::Ignored,
            },
            Mode::Numbers(n) if n <= 10 => match digit(key) {
                Some(0) if n == 10 => KeyResult::Pick(10),
                Some(d) if (1..=u32::from(n)).contains(&d) => KeyResult::Pick(d as u8),
                _ => KeyResult::Ignored,
            },
            Mode::Numbers(n) => self.type_digit(u32::from(n), key, now),
        }
    }

    /// Uses a half-typed number once the player stops typing.
    pub fn timeout(&mut self, now: f64) -> Option<u8> {
        let pick = self.pending()?;
        if now - self.typed_at < PAUSE_MS {
            return None;
        }
        self.clear();
        Some(pick)
    }

    fn type_digit(&mut self, max: u32, key: &str, now: f64) -> KeyResult {
        match key {
            "Enter" => {
                return match self.pending() {
                    Some(pick) => {
                        self.clear();
                        KeyResult::Pick(pick)
                    }
                    None => KeyResult::Ignored,
                };
            }
            "Escape" | "Backspace" if self.typed > 0 => {
                self.clear();
                return KeyResult::Pending;
            }
            _ => {}
        }
        let Some(d) = digit(key) else {
            return KeyResult::Ignored;
        };

        let typed = self.typed * 10 + d;
        if typed > max {
            // Too big to be a continuation, so the number typed so far is
            // finished and this digit starts the next one.
            let finished = self.typed;
            self.typed = d;
            self.typed_at = now;
            return KeyResult::Pick(finished as u8);
        }
        if typed == 0 {
            self.clear();
            return KeyResult::Pending;
        }
        if typed * 10 > max {
            // No more digits could follow, so this is the pick.
            self.clear();
            return KeyResult::Pick(typed as u8);
        }
        self.typed = typed;
        self.typed_at = now;
        KeyResult::Pending
    }
}

fn digit(key: &str) -> Option<u32> {
    match key.as_bytes() {
        [c] if c.is_ascii_digit() => Some(u32::from(c - b'0')),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn press_all(mode: Mode, keys: &[&str]) -> Vec<KeyResult> {
        let mut state = Keys::default();
        keys.iter().map(|k| state.press(mode, k, 0.0)).collect()
    }

    #[test]
    fn arrows_pick_left_and_right() {
        assert_eq!(
            press_all(Mode::LeftRight, &["ArrowLeft", "ArrowRight", "1"]),
            [KeyResult::Pick(1), KeyResult::Pick(2), KeyResult::Ignored]
        );
    }

    #[test]
    fn letters_ignore_case() {
        assert_eq!(
            press_all(Mode::Letters, &["a", "Z", "5", "Shift"]),
            [
                KeyResult::Pick(1),
                KeyResult::Pick(26),
                KeyResult::Ignored,
                KeyResult::Ignored
            ]
        );
    }

    #[test]
    fn zero_means_ten_only_in_one_to_ten() {
        assert_eq!(press_all(Mode::Numbers(10), &["0"]), [KeyResult::Pick(10)]);
        assert_eq!(
            press_all(Mode::Numbers(5), &["0", "6"]),
            [KeyResult::Ignored; 2]
        );
    }

    #[test]
    fn two_digit_numbers() {
        use KeyResult::*;
        assert_eq!(press_all(Mode::Numbers(20), &["3"]), [Pick(3)]);
        assert_eq!(
            press_all(Mode::Numbers(20), &["1", "7"]),
            [Pending, Pick(17)]
        );
        assert_eq!(
            press_all(Mode::Numbers(20), &["2", "5"]),
            [Pending, Pick(2)]
        );
        assert_eq!(
            press_all(Mode::Numbers(20), &["1", "Enter"]),
            [Pending, Pick(1)]
        );
    }

    #[test]
    fn up_to_one_hundred() {
        use KeyResult::*;
        assert_eq!(
            press_all(Mode::Numbers(100), &["4", "2"]),
            [Pending, Pick(42)]
        );
        assert_eq!(
            press_all(Mode::Numbers(100), &["1", "0", "0"]),
            [Pending, Pending, Pick(100)]
        );
        assert_eq!(
            press_all(Mode::Numbers(100), &["0", "7", "Enter"]),
            [Pending, Pending, Pick(7)]
        );
    }

    #[test]
    fn overflowing_digit_starts_the_next_number() {
        let mut keys = Keys::default();
        let mode = Mode::Numbers(100);
        assert_eq!(keys.press(mode, "1", 0.0), KeyResult::Pending);
        assert_eq!(keys.press(mode, "0", 0.0), KeyResult::Pending);
        assert_eq!(keys.press(mode, "3", 0.0), KeyResult::Pick(10));
        assert_eq!(keys.pending(), Some(3));
        assert_eq!(keys.press(mode, "5", 0.0), KeyResult::Pick(35));
    }

    #[test]
    fn pause_submits_what_was_typed() {
        let mut keys = Keys::default();
        assert_eq!(
            keys.press(Mode::Numbers(100), "8", 1_000.0),
            KeyResult::Pending
        );
        assert_eq!(keys.timeout(1_500.0), None);
        assert_eq!(keys.timeout(2_000.0), Some(8));
        assert_eq!(keys.pending(), None);
    }
}
