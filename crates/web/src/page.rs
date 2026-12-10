//! Finds the elements in `index.html` and keeps them in sync with the game.

use mind_reader::{Game, Status, Turn};
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{Document, Element, HtmlSelectElement};

use crate::mode::Mode;

pub struct Page {
    document: Document,
    menu: HtmlSelectElement,
    pad: Element,
    restart: Element,
    board: Element,
    ring_you: Element,
    ring_computer: Element,
    clock: Element,
    clock_label: Element,
    score_you: Element,
    score_computer: Element,
    goal_you: Element,
    goal_computer: Element,
    last: Element,
    stats: Element,
    history: Element,
    history_rows: Element,
    rule_pick: Element,
    rule_you: Element,
    rule_computer: Element,
    rule_seconds: Element,
    buttons: Vec<Element>,
    rows_shown: usize,
}

impl Page {
    pub fn find(document: &Document) -> Result<Self, JsValue> {
        let get = |id: &str| {
            document
                .get_element_by_id(id)
                .ok_or_else(|| JsValue::from_str(&format!("missing #{id}")))
        };
        Ok(Self {
            document: document.clone(),
            menu: get("mode")?.dyn_into()?,
            pad: get("pad")?,
            restart: get("restart")?,
            board: get("board")?,
            ring_you: get("ring-you")?,
            ring_computer: get("ring-computer")?,
            clock: get("clock")?,
            clock_label: get("clock-label")?,
            score_you: get("score-you")?,
            score_computer: get("score-computer")?,
            goal_you: get("goal-you")?,
            goal_computer: get("goal-computer")?,
            last: get("last")?,
            stats: get("stats")?,
            history: get("history")?,
            history_rows: get("history-rows")?,
            rule_pick: get("rule-pick")?,
            rule_you: get("rule-you")?,
            rule_computer: get("rule-computer")?,
            rule_seconds: get("rule-seconds")?,
            buttons: Vec::new(),
            rows_shown: 0,
        })
    }

    pub fn pad(&self) -> Element {
        self.pad.clone()
    }

    pub fn menu(&self) -> Element {
        self.menu.clone().into()
    }

    pub fn restart_button(&self) -> Element {
        self.restart.clone()
    }

    pub fn selected_mode(&self) -> Option<Mode> {
        Mode::parse(&self.menu.value())
    }

    /// Lets the keyboard go back to the game after the mode is changed.
    pub fn release_menu_focus(&self) {
        let _ = self.menu.blur();
    }

    /// Sets up the page for a new game in `mode`.
    pub fn reset(&mut self, mode: Mode) {
        self.pad.set_inner_html("");
        self.buttons.clear();
        for choice in 1..=mode.choices() {
            let Ok(button) = self.document.create_element("button") else {
                continue;
            };
            let _ = button.set_attribute("type", "button");
            let _ = button.set_attribute("data-choice", &choice.to_string());
            button.set_text_content(Some(&mode.label(choice)));
            let _ = self.pad.append_child(&button);
            self.buttons.push(button);
        }
        let _ = self
            .pad
            .set_attribute("style", &format!("--columns: {}", mode.columns()));
        let classes = self.pad.class_list();
        let _ = classes.toggle_with_force("dense", mode.is_dense());
        let _ = classes.toggle_with_force("wide", mode == Mode::LeftRight);

        self.history_rows.set_inner_html("");
        self.rows_shown = 0;
        set_text(&self.rule_pick, &mode.how_to_pick());
    }

    pub fn render(&mut self, game: &Game, mode: Mode, typing: Option<u8>) {
        let rules = game.rules();
        let (you, computer) = (game.player_points(), game.computer_points());
        let (you_need, computer_needs) = (rules.player_target(), rules.computer_target());

        // Each side fills half the ring as it closes in on its target: you
        // clockwise from the top, the computer counter-clockwise.
        let share =
            |points: u32, target: u32| f64::from(points.min(target)) / f64::from(target) * 50.0;
        set_arc(&self.ring_you, share(you, you_need), false);
        set_arc(&self.ring_computer, share(computer, computer_needs), true);

        set_text(&self.score_you, &you.to_string());
        set_text(&self.score_computer, &computer.to_string());
        for (element, value) in [
            (&self.goal_you, you_need),
            (&self.goal_computer, computer_needs),
            (&self.rule_you, you_need),
            (&self.rule_computer, computer_needs),
            (&self.rule_seconds, rules.turn_seconds()),
        ] {
            set_text(element, &value.to_string());
        }

        let over = game.status().is_over();
        let _ = self.board.class_list().toggle_with_force("over", over);
        let (clock, label) = match game.status() {
            Status::PlayerWon => ("You win".to_string(), "nice job"),
            Status::ComputerWon => ("You lose".to_string(), "try again"),
            Status::Ready | Status::Playing => {
                let seconds = game.seconds_left();
                let unit = if seconds == 1 { "second" } else { "seconds" };
                (seconds.to_string(), unit)
            }
        };
        set_text(&self.clock, &clock);
        set_text(&self.clock_label, label);

        set_text(&self.last, &describe_turn(game, mode));
        set_text(&self.stats, &describe_stats(game));
        self.mark_buttons(game.last_turn(), typing, over);
        self.add_history_rows(game, mode);
    }

    fn mark_buttons(&self, turn: Option<Turn>, typing: Option<u8>, disabled: bool) {
        let (pick, guess) = match turn {
            Some(Turn::Picked { pick, guess }) => (Some(pick), Some(guess)),
            _ => (None, None),
        };
        for (choice, button) in (1u8..).zip(&self.buttons) {
            let classes = button.class_list();
            let _ = classes.toggle_with_force("picked", pick == Some(choice));
            let _ = classes.toggle_with_force("guessed", guess == Some(choice));
            let _ = classes.toggle_with_force("typing", typing == Some(choice));
            let _ = button.toggle_attribute_with_force("disabled", disabled);
        }
    }

    /// Adds rows for any turns not shown yet, newest at the top.
    fn add_history_rows(&mut self, game: &Game, mode: Mode) {
        let turns = game.turns();
        for (index, turn) in turns.iter().enumerate().skip(self.rows_shown) {
            let Ok(row) = self.document.create_element("tr") else {
                continue;
            };
            let (pick, guess) = match *turn {
                Turn::Picked { pick, guess } => (mode.label(pick), mode.label(guess)),
                Turn::TimedOut => ("too slow".to_string(), "-".to_string()),
            };
            for (text, class) in [
                ((index + 1).to_string(), "round"),
                (pick, "you"),
                (guess, "computer"),
            ] {
                if let Ok(cell) = self.document.create_element("td") {
                    cell.set_class_name(class);
                    cell.set_text_content(Some(&text));
                    let _ = row.append_child(&cell);
                }
            }
            if turn.is_hit() {
                row.set_class_name("caught");
            }
            let _ = self.history_rows.prepend_with_node_1(&row);
        }
        self.rows_shown = turns.len();
        let _ = self
            .history
            .toggle_attribute_with_force("hidden", turns.is_empty());
    }
}

fn describe_turn(game: &Game, mode: Mode) -> String {
    match game.last_turn() {
        None => "Make your first pick to start.".to_string(),
        Some(Turn::Picked { pick, guess }) => mode.describe_round(pick, guess),
        Some(Turn::TimedOut) => "Too slow. You lose a point.".to_string(),
    }
}

fn describe_stats(game: &Game) -> String {
    let rounds = game.rounds();
    if rounds == 0 {
        return String::new();
    }
    let hits = game.hits();
    let rate = (hits * 100 + rounds / 2) / rounds;
    let choices = usize::from(game.rules().choices());
    let chance = (100 + choices / 2) / choices;
    let mut text = format!(
        "The computer has guessed right {hits} out of {rounds} times ({rate}%). \
         Guessing at random would get about {chance}%."
    );
    if let Some(leader) = game.leader() {
        text.push_str(&format!(" Best predictor right now: {leader}."));
    }
    text
}

/// Draws an arc covering `percent` of a ring with `pathLength="100"`.
/// Clockwise arcs start at the top; counter-clockwise ones end there.
fn set_arc(ring: &Element, percent: f64, counter_clockwise: bool) {
    let offset = if counter_clockwise {
        percent - 100.0
    } else {
        0.0
    };
    // Inline style rather than attributes, so the CSS transition applies.
    let style = format!("stroke-dasharray: {percent:.2} 100; stroke-dashoffset: {offset:.2}");
    if ring.get_attribute("style").as_deref() != Some(style.as_str()) {
        let _ = ring.set_attribute("style", &style);
    }
}

fn set_text(element: &Element, text: &str) {
    if element.text_content().as_deref() != Some(text) {
        element.set_text_content(Some(text));
    }
}
