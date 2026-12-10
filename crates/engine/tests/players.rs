//! Plays the reader against a few scripted players and checks it does
//! clearly better than chance against predictable ones, and about chance
//! against a truly random one.

use mind_reader::{MindReader, Rng};

/// Runs `rounds` turns and returns the fraction the reader guessed right.
fn hit_rate(choices: u8, rounds: usize, mut player: impl FnMut(&MindReader) -> u8) -> f64 {
    let mut reader = MindReader::new(choices, 12345);
    let mut hits = 0;
    for _ in 0..rounds {
        let pick = player(&reader);
        if reader.observe(pick) {
            hits += 1;
        }
    }
    hits as f64 / rounds as f64
}

#[test]
fn random_player_is_near_chance() {
    let mut rng = Rng::new(99);
    let rate = hit_rate(10, 3000, |_| rng.below(10) as u8);
    assert!((0.07..0.13).contains(&rate), "rate {rate}");
}

#[test]
fn counting_player_is_read() {
    let mut next = 0u8;
    let rate = hit_rate(10, 100, |_| {
        next = (next + 1) % 10;
        next
    });
    assert!(rate > 0.85, "rate {rate}");
}

#[test]
fn repeating_pattern_is_read() {
    let pattern = [3u8, 7, 1, 9, 4];
    let mut i = 0;
    let rate = hit_rate(10, 100, |_| {
        i += 1;
        pattern[i % pattern.len()]
    });
    assert!(rate > 0.75, "rate {rate}");
}

#[test]
fn player_who_avoids_recent_numbers_is_read() {
    // A common "trying to be random" habit: never reuse any of the last few
    // numbers. Perfect play against this player wins 1 in 6.
    let mut rng = Rng::new(7);
    let rate = hit_rate(10, 2000, |reader| {
        let recent: Vec<u8> = reader
            .history()
            .picks()
            .iter()
            .rev()
            .take(4)
            .copied()
            .collect();
        let allowed: Vec<u8> = (0..10).filter(|n| !recent.contains(n)).collect();
        allowed[rng.below(allowed.len())]
    });
    assert!(rate > 0.14, "rate {rate}");
}

#[test]
fn player_who_copies_the_last_guess_is_read() {
    let rate = hit_rate(8, 200, |reader| {
        reader.history().last_guess().map_or(0, |g| (g + 3) % 8)
    });
    assert!(rate > 0.8, "rate {rate}");
}

#[test]
fn win_stay_lose_shift_player_is_read() {
    // Repeat after a miss, move up two after being caught.
    let rate = hit_rate(6, 300, |reader| {
        let h = reader.history();
        match h.last_pick() {
            None => 0,
            Some(last) if h.was_hit(h.len() - 1) => (last + 2) % 6,
            Some(last) => last,
        }
    });
    assert!(rate > 0.6, "rate {rate}");
}

#[test]
fn adapts_when_the_player_switches_strategy() {
    let mut reader = MindReader::new(10, 1);
    let mut late_hits = 0;
    for turn in 0..120 {
        let pick = if turn < 60 {
            (turn % 10) as u8
        } else {
            [2u8, 8][turn % 2]
        };
        let hit = reader.observe(pick);
        if turn >= 80 && hit {
            late_hits += 1;
        }
    }
    assert!(late_hits >= 35, "late hits {late_hits}");
}
