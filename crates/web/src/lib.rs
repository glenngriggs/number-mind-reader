//! Wires the game engine up to the page in `site/index.html`.
//!
//! All game logic lives in the `mind-reader` crate. This crate only listens
//! for input, drives the clock and redraws the page.

mod keys;
mod mode;
mod page;

use std::cell::RefCell;
use std::rc::Rc;

use keys::{KeyResult, Keys};
use mind_reader::Game;
use mode::Mode;
use page::Page;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{Element, Event, EventTarget, KeyboardEvent};

const CLOCK_INTERVAL_MS: i32 = 100;

type Shared = Rc<RefCell<App>>;

struct App {
    mode: Mode,
    game: Game,
    page: Page,
    keys: Keys,
    last_tick: f64,
}

impl App {
    fn restart(&mut self, mode: Mode) {
        self.mode = mode;
        self.game = new_game(mode);
        self.keys.clear();
        self.page.reset(mode);
        self.render();
    }

    /// Plays a pick. Doesn't touch the keyboard state, because a key press
    /// can finish one number and start the next.
    fn pick(&mut self, choice: u8) {
        if self.game.play(choice).is_ok() {
            self.last_tick = js_sys::Date::now();
        }
        self.render();
    }

    fn click(&mut self, choice: u8) {
        self.keys.clear();
        self.pick(choice);
    }

    fn key(&mut self, key: &str) -> bool {
        match self.keys.press(self.mode, key, js_sys::Date::now()) {
            KeyResult::Ignored => false,
            KeyResult::Pending => {
                self.render();
                true
            }
            KeyResult::Pick(choice) => {
                self.pick(choice);
                true
            }
        }
    }

    fn tick(&mut self) {
        let now = js_sys::Date::now();
        if let Some(choice) = self.keys.timeout(now) {
            return self.pick(choice);
        }
        let elapsed = (now - self.last_tick).max(0.0) as u32;
        self.last_tick = now;
        let before = self.game.seconds_left();
        let timed_out = self.game.advance(elapsed).is_some();
        if timed_out {
            self.keys.clear();
        }
        if timed_out || self.game.seconds_left() != before {
            self.render();
        }
    }

    fn render(&mut self) {
        self.page.render(&self.game, self.mode, self.keys.pending());
    }
}

#[wasm_bindgen(start)]
pub fn start() -> Result<(), JsValue> {
    let window = web_sys::window().ok_or("no window")?;
    let document = window.document().ok_or("no document")?;
    let page = Page::find(&document)?;

    let mode = page.selected_mode().unwrap_or(Mode::DEFAULT);
    let (pad, menu, restart) = (page.pad(), page.menu(), page.restart_button());
    let app: Shared = Rc::new(RefCell::new(App {
        mode,
        game: new_game(mode),
        page,
        keys: Keys::default(),
        last_tick: js_sys::Date::now(),
    }));
    app.borrow_mut().restart(mode);

    on(&pad, "click", &app, |app, event: Event| {
        if let Some(choice) = clicked_choice(&event) {
            app.click(choice);
        }
    })?;

    on(&document, "keydown", &app, |app, event: KeyboardEvent| {
        if is_game_key(&event) && app.key(&event.key()) {
            event.prevent_default();
        }
    })?;

    on(&menu, "change", &app, |app, _: Event| {
        if let Some(mode) = app.page.selected_mode() {
            app.restart(mode);
        }
        app.page.release_menu_focus();
    })?;

    on(&restart, "click", &app, |app, _: Event| {
        let mode = app.mode;
        app.restart(mode);
    })?;

    let clock_app = Rc::clone(&app);
    let clock = Closure::<dyn FnMut()>::new(move || clock_app.borrow_mut().tick());
    window.set_interval_with_callback_and_timeout_and_arguments_0(
        clock.as_ref().unchecked_ref(),
        CLOCK_INTERVAL_MS,
    )?;
    // The clock runs for as long as the page is open.
    clock.forget();

    Ok(())
}

fn new_game(mode: Mode) -> Game {
    Game::new(mode.choices(), random_seed()).expect("every mode has a valid number of choices")
}

fn random_seed() -> u64 {
    let half = || (js_sys::Math::random() * f64::from(u32::MAX)) as u64;
    (half() << 32) | half()
}

/// Adds an event listener that gets mutable access to the app.
fn on<E: JsCast + 'static>(
    target: &EventTarget,
    kind: &str,
    app: &Shared,
    mut handler: impl FnMut(&mut App, E) + 'static,
) -> Result<(), JsValue> {
    let app = Rc::clone(app);
    let closure = Closure::<dyn FnMut(Event)>::new(move |event: Event| {
        if let Ok(event) = event.dyn_into::<E>() {
            handler(&mut app.borrow_mut(), event);
        }
    });
    target.add_event_listener_with_callback(kind, closure.as_ref().unchecked_ref())?;
    // Listeners are attached once and live for as long as the page does.
    closure.forget();
    Ok(())
}

fn clicked_choice(event: &Event) -> Option<u8> {
    let target = event.target()?.dyn_into::<Element>().ok()?;
    let button = target.closest("button[data-choice]").ok()??;
    button.get_attribute("data-choice")?.parse().ok()
}

/// Skips shortcuts, held-down keys and typing inside form controls.
fn is_game_key(event: &KeyboardEvent) -> bool {
    if event.ctrl_key() || event.meta_key() || event.alt_key() || event.repeat() {
        return false;
    }
    let in_form_control = event
        .target()
        .and_then(|t| t.dyn_into::<Element>().ok())
        .is_some_and(|el| matches!(el.tag_name().as_str(), "SELECT" | "INPUT" | "TEXTAREA"));
    !in_form_control
}
