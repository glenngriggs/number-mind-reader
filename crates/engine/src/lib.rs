//! A small online-learning engine that tries to guess which number a person
//! will pick next.
//!
//! The idea comes from Shannon's mind-reading machine (1953), Hagelbarger's
//! SEER (1956) and the MIT Media Lab "Mind Reader" game. Those all worked with
//! two options. This crate generalises the approach to any number of options.
//!
//! A [`MindReader`] runs a set of simple [`Expert`]s side by side. Each expert
//! produces a probability distribution over the next pick. Experts are scored
//! on how well they predicted recent picks and their forecasts are blended
//! with exponential weights, so whichever strategy best fits the player right
//! now has the most say.
//!
//! [`Game`] wraps the reader with scoring and a turn timer.

mod experts;
mod game;
mod history;
mod reader;
mod rng;

pub use experts::{ContextModel, Expert, Staleness, View};
pub use game::{Game, GameError, Rules, Status, Turn, MAX_CHOICES, MIN_CHOICES};
pub use history::History;
pub use reader::MindReader;
pub use rng::Rng;
