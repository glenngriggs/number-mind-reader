use std::fmt;

use crate::reader::MindReader;

pub const MIN_CHOICES: u8 = 2;
pub const MAX_CHOICES: u8 = 100;

/// Time the player gets for each pick, in milliseconds.
const TURN_MS: u32 = 5_000;

/// Scoring for a game with a given number of choices.
///
/// With `n` choices a random guesser is right one time in `n`. The computer
/// gets `n - 1` points for a correct guess and the player gets 1 point for
/// every miss, so pure chance is an even match whatever `n` is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rules {
    choices: u8,
    target: u32,
}

impl Rules {
    pub fn new(choices: u8) -> Result<Self, GameError> {
        if !(MIN_CHOICES..=MAX_CHOICES).contains(&choices) {
            return Err(GameError::ChoicesOutOfRange(choices));
        }
        let per_hit = u32::from(choices) - 1;
        // A random guesser lands about one hit every `n` rounds. Asking for
        // ceil(50 / n) hits keeps a game at roughly 50 rounds, like the
        // two-choice original. With 50 or more choices a single hit wins.
        let hits_needed = 50u32.div_ceil(u32::from(choices));
        Ok(Self {
            choices,
            target: hits_needed * per_hit,
        })
    }

    pub fn choices(&self) -> u8 {
        self.choices
    }

    /// Points needed to win.
    pub fn target(&self) -> u32 {
        self.target
    }

    /// Points the computer gets for a correct guess.
    pub fn points_per_hit(&self) -> u32 {
        u32::from(self.choices) - 1
    }

    pub fn turn_seconds(&self) -> u32 {
        TURN_MS / 1_000
    }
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
    pub fn computer_scored(self) -> bool {
        match self {
            Turn::Picked { pick, guess } => pick == guess,
            Turn::TimedOut => true,
        }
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
            time_left_ms: TURN_MS,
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

    pub fn player_points(&self) -> u32 {
        self.player_points
    }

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
    /// has been made. Returns the turn if the player ran out of time.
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
        if turn.computer_scored() {
            self.computer_points += self.rules.points_per_hit();
        } else {
            self.player_points += 1;
        }
        self.turns.push(turn);
        self.time_left_ms = TURN_MS;
        self.status = if self.player_points >= self.rules.target() {
            Status::PlayerWon
        } else if self.computer_points >= self.rules.target() {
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
    fn rules_scale_with_choices() {
        let two = Rules::new(2).unwrap();
        assert_eq!((two.points_per_hit(), two.target()), (1, 25));
        let ten = Rules::new(10).unwrap();
        assert_eq!((ten.points_per_hit(), ten.target()), (9, 45));
        let twenty = Rules::new(20).unwrap();
        assert_eq!((twenty.points_per_hit(), twenty.target()), (19, 57));
        let hundred = Rules::new(100).unwrap();
        assert_eq!((hundred.points_per_hit(), hundred.target()), (99, 99));
        assert_eq!(Rules::new(1), Err(GameError::ChoicesOutOfRange(1)));
        assert_eq!(Rules::new(101), Err(GameError::ChoicesOutOfRange(101)));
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
            assert_eq!((game.computer_points(), game.player_points()), (9, 0));
        } else {
            assert_eq!((game.computer_points(), game.player_points()), (0, 1));
        }
    }

    #[test]
    fn clock_only_runs_after_first_pick() {
        let mut game = Game::new(5, 0).unwrap();
        assert_eq!(game.advance(60_000), None);
        game.play(1).unwrap();
        let before = game.computer_points();
        assert_eq!(game.advance(1_200), None);
        assert_eq!(game.seconds_left(), 4);
        assert_eq!(game.advance(TURN_MS - 1_201), None);
        assert_eq!(game.seconds_left(), 1);
        assert_eq!(game.advance(1), Some(Turn::TimedOut));
        assert_eq!(game.computer_points(), before + 4);
        assert_eq!(game.seconds_left(), 5);
    }

    #[test]
    fn game_ends_and_refuses_more_picks() {
        let mut game = Game::new(2, 11).unwrap();
        while !game.status().is_over() {
            game.play(1).unwrap();
        }
        assert_eq!(game.status(), Status::ComputerWon);
        assert_eq!(game.play(1), Err(GameError::GameOver));
        assert_eq!(game.advance(TURN_MS), None);
    }
}
