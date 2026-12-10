use std::fmt;

use crate::history::History;
use crate::reader::MindReader;

pub const MIN_CHOICES: u8 = 2;
pub const MAX_CHOICES: u8 = 100;

/// Time the player gets for each pick, in milliseconds.
const TURN_MS: u32 = 5_000;
/// Big boards take longer to scan, so they get a bit more time.
const LONG_TURN_MS: u32 = 8_000;

/// Targets for a game with a given number of choices.
///
/// The computer scores a point for each correct guess and the player scores a
/// point for each miss. A random guesser is right one time in `n`, so the two
/// sides need very different targets. The computer's target keeps games at
/// around 50 rounds, and the player's target is then chosen so that a player
/// picking at random has as close to a 50/50 chance of winning as possible.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rules {
    choices: u8,
    computer_target: u32,
    player_target: u32,
}

impl Rules {
    pub fn new(choices: u8) -> Result<Self, GameError> {
        if !(MIN_CHOICES..=MAX_CHOICES).contains(&choices) {
            return Err(GameError::ChoicesOutOfRange(choices));
        }
        let computer_target = 50u32.div_ceil(u32::from(choices));
        let chance = 1.0 / f64::from(choices);
        Ok(Self {
            choices,
            computer_target,
            player_target: fair_player_target(computer_target, chance),
        })
    }

    pub fn choices(&self) -> u8 {
        self.choices
    }

    /// Correct guesses the computer needs to win.
    pub fn computer_target(&self) -> u32 {
        self.computer_target
    }

    /// Misses the player needs to win.
    pub fn player_target(&self) -> u32 {
        self.player_target
    }

    pub fn turn_ms(&self) -> u32 {
        if self.choices > 20 {
            LONG_TURN_MS
        } else {
            TURN_MS
        }
    }

    pub fn turn_seconds(&self) -> u32 {
        self.turn_ms() / 1_000
    }

    /// Chance that the computer wins if it guesses at random.
    pub fn computer_win_chance(&self) -> f64 {
        computer_win_chance(
            self.computer_target,
            self.player_target,
            1.0 / f64::from(self.choices),
        )
    }
}

/// Probability of `hits` successes coming before `misses` failures when each
/// round succeeds with probability `p`. That's the chance of at least `hits`
/// successes in `hits + misses - 1` rounds.
fn computer_win_chance(hits: u32, misses: u32, p: f64) -> f64 {
    let rounds = hits + misses - 1;
    // Sum P(X = i) for i < hits and take the complement.
    let mut term = (1.0 - p).powi(rounds as i32);
    let mut below = 0.0;
    for i in 0..hits {
        below += term;
        term *= f64::from(rounds - i) / f64::from(i + 1) * p / (1.0 - p);
    }
    (1.0 - below).clamp(0.0, 1.0)
}

/// The player target that makes chance play closest to an even game.
fn fair_player_target(hits: u32, p: f64) -> u32 {
    let mut best = (1, f64::INFINITY);
    for misses in 1..=2_000 {
        let chance = computer_win_chance(hits, misses, p);
        let gap = (chance - 0.5).abs();
        if gap < best.1 {
            best = (misses, gap);
        }
        if chance > 0.5 {
            break;
        }
    }
    best.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Waiting for the first pick. The clock isn't running yet.
    Ready,
    Playing,
    PlayerWon,
    ComputerWon,
}

impl Status {
    pub fn is_over(self) -> bool {
        matches!(self, Status::PlayerWon | Status::ComputerWon)
    }
}

/// What happened on the most recent turn. Numbers are one-based.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Turn {
    Picked { pick: u8, guess: u8 },
    TimedOut,
}

impl Turn {
    /// Whether the computer guessed this pick.
    pub fn is_hit(self) -> bool {
        matches!(self, Turn::Picked { pick, guess } if pick == guess)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameError {
    ChoicesOutOfRange(u8),
    PickOutOfRange { pick: u8, choices: u8 },
    GameOver,
}

impl fmt::Display for GameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GameError::ChoicesOutOfRange(n) => write!(
                f,
                "number of choices must be between {MIN_CHOICES} and {MAX_CHOICES}, got {n}"
            ),
            GameError::PickOutOfRange { pick, choices } => {
                write!(f, "pick must be between 1 and {choices}, got {pick}")
            }
            GameError::GameOver => write!(f, "the game is already over"),
        }
    }
}

impl std::error::Error for GameError {}

/// One game against the reader.
pub struct Game {
    rules: Rules,
    reader: MindReader,
    player_points: u32,
    computer_points: u32,
    time_left_ms: u32,
    status: Status,
    turns: Vec<Turn>,
}

impl Game {
    pub fn new(choices: u8, seed: u64) -> Result<Self, GameError> {
        let rules = Rules::new(choices)?;
        Ok(Self {
            rules,
            reader: MindReader::new(choices, seed),
            player_points: 0,
            computer_points: 0,
            time_left_ms: rules.turn_ms(),
            status: Status::Ready,
            turns: Vec::new(),
        })
    }

    pub fn rules(&self) -> Rules {
        self.rules
    }

    pub fn status(&self) -> Status {
        self.status
    }

    /// Misses so far, minus a point for each timeout.
    pub fn player_points(&self) -> u32 {
        self.player_points
    }

    /// Correct guesses so far.
    pub fn computer_points(&self) -> u32 {
        self.computer_points
    }

    /// Whole seconds left for the current pick, rounded up.
    pub fn seconds_left(&self) -> u32 {
        self.time_left_ms.div_ceil(1_000)
    }

    pub fn last_turn(&self) -> Option<Turn> {
        self.turns.last().copied()
    }

    /// Every turn so far, oldest first, including timeouts.
    pub fn turns(&self) -> &[Turn] {
        &self.turns
    }

    /// Picks and guesses so far, zero-based.
    pub fn history(&self) -> &History {
        self.reader.history()
    }

    /// Rounds where the player actually picked a number.
    pub fn rounds(&self) -> usize {
        self.reader.history().len()
    }

    /// Rounds the computer guessed right (timeouts not included).
    pub fn hits(&self) -> usize {
        let h = self.reader.history();
        (0..h.len()).filter(|&t| h.was_hit(t)).count()
    }

    /// The expert currently doing best, if there's enough history.
    pub fn leader(&self) -> Option<String> {
        self.reader.leader()
    }

    /// Plays a one-based `pick` against the computer's hidden guess.
    pub fn play(&mut self, pick: u8) -> Result<Turn, GameError> {
        if self.status.is_over() {
            return Err(GameError::GameOver);
        }
        let choices = self.rules.choices();
        if !(1..=choices).contains(&pick) {
            return Err(GameError::PickOutOfRange { pick, choices });
        }

        let guess = self.reader.guess() + 1;
        self.reader.observe(pick - 1);
        let turn = Turn::Picked { pick, guess };
        self.finish_turn(turn);
        Ok(turn)
    }

    /// Runs the turn clock forward. The clock only runs once the first pick
    /// has been made. Running out of time costs the player a point. Returns
    /// the turn if that happened.
    pub fn advance(&mut self, elapsed_ms: u32) -> Option<Turn> {
        if self.status != Status::Playing {
            return None;
        }
        self.time_left_ms = self.time_left_ms.saturating_sub(elapsed_ms);
        if self.time_left_ms > 0 {
            return None;
        }
        self.finish_turn(Turn::TimedOut);
        Some(Turn::TimedOut)
    }

    fn finish_turn(&mut self, turn: Turn) {
        match turn {
            Turn::TimedOut => self.player_points = self.player_points.saturating_sub(1),
            turn if turn.is_hit() => self.computer_points += 1,
            _ => self.player_points += 1,
        }
        self.turns.push(turn);
        self.time_left_ms = self.rules.turn_ms();
        self.status = if self.player_points >= self.rules.player_target() {
            Status::PlayerWon
        } else if self.computer_points >= self.rules.computer_target() {
            Status::ComputerWon
        } else {
            Status::Playing
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets() {
        let target = |n| {
            let r = Rules::new(n).unwrap();
            (r.computer_target(), r.player_target())
        };
        assert_eq!(target(2), (25, 25));
        assert_eq!(target(10).0, 5);
        assert_eq!(target(100), (1, 69));
        assert_eq!(Rules::new(1), Err(GameError::ChoicesOutOfRange(1)));
        assert_eq!(Rules::new(101), Err(GameError::ChoicesOutOfRange(101)));
    }

    #[test]
    fn random_play_is_an_even_match() {
        for n in MIN_CHOICES..=MAX_CHOICES {
            let chance = Rules::new(n).unwrap().computer_win_chance();
            assert!((0.45..=0.55).contains(&chance), "{n} choices: {chance}");
        }
    }

    #[test]
    fn win_chance_matches_simple_cases() {
        // One hit needed, one miss needed: whoever goes first wins.
        assert!((computer_win_chance(1, 1, 0.3) - 0.3).abs() < 1e-12);
        // One hit before two misses: hit now, or miss then hit.
        assert!((computer_win_chance(1, 2, 0.5) - 0.75).abs() < 1e-12);
    }

    #[test]
    fn rejects_out_of_range_picks() {
        let mut game = Game::new(10, 0).unwrap();
        assert!(game.play(0).is_err());
        assert!(game.play(11).is_err());
        assert!(game.play(10).is_ok());
    }

    #[test]
    fn scoring_matches_guess() {
        let mut game = Game::new(10, 5).unwrap();
        let Turn::Picked { pick, guess } = game.play(4).unwrap() else {
            panic!("expected a pick");
        };
        if pick == guess {
            assert_eq!((game.computer_points(), game.player_points()), (1, 0));
        } else {
            assert_eq!((game.computer_points(), game.player_points()), (0, 1));
        }
    }

    #[test]
    fn clock_only_runs_after_first_pick() {
        let mut game = Game::new(5, 0).unwrap();
        assert_eq!(game.advance(60_000), None);
        game.play(1).unwrap();
        let (you, computer) = (game.player_points(), game.computer_points());
        assert_eq!(game.advance(1_200), None);
        assert_eq!(game.seconds_left(), 4);
        assert_eq!(game.advance(TURN_MS - 1_201), None);
        assert_eq!(game.seconds_left(), 1);
        assert_eq!(game.advance(1), Some(Turn::TimedOut));
        assert_eq!(game.player_points(), you.saturating_sub(1));
        assert_eq!(game.computer_points(), computer);
        assert_eq!(game.seconds_left(), 5);
    }

    #[test]
    fn big_boards_get_more_time() {
        assert_eq!(Rules::new(20).unwrap().turn_seconds(), 5);
        assert_eq!(Rules::new(26).unwrap().turn_seconds(), 8);
    }

    #[test]
    fn game_ends_and_refuses_more_picks() {
        let mut game = Game::new(2, 11).unwrap();
        while !game.status().is_over() {
            game.play(1).unwrap();
        }
        assert_eq!(game.status(), Status::ComputerWon);
        assert_eq!(game.play(1), Err(GameError::GameOver));
        assert_eq!(game.advance(LONG_TURN_MS), None);
    }
}
