//! A small online-learning engine that tries to guess which number a person
//! will pick next.
//!
//! The idea comes from Shannon's mind-reading machine (1953), Hagelbarger's
//! SEER (1956) and the MIT Media Lab "Mind Reader" game. Those all worked with
//! two options. This crate generalises the approach to any number of options.
//!
//! A [`MindReader`] runs a set of [`Expert`]s side by side: a learned model of
//! the player's habits ([`Habits`]), context models that count favourite picks
//! and moves and spot repeating sequences and reactions ([`ContextModel`]),
//! and a few simple rules of thumb.
//! Each expert produces a probability distribution over the next pick. The
//! forecasts are combined in the log domain with weights learned online,
//! PAQ-style, so experts that fit the player get more say and experts that
//! agree back each other up. When one expert is clearly reading the player
//! better than the combination, the reader switches to it.
//!
//! [`Game`] wraps the reader with scoring and a turn timer.

mod experts;
mod game;
mod habits;
mod history;
mod linalg;
mod mixer;
mod reader;
mod rng;

pub use experts::{ContextModel, Cycle, Expert, Staleness, Underused, View};
pub use game::{Game, GameError, Rules, Status, Turn, MAX_CHOICES, MIN_CHOICES};
pub use habits::Habits;
pub use history::History;
pub use reader::MindReader;
pub use rng::Rng;
