//! Replays recorded human sequences against the predictor.
//!
//! A data file holds one sequence per line as comma-separated zero-based
//! picks. Lines starting with `#` are comments, and one of them must give the
//! number of choices as `# n=<count>`. Blank lines are ignored.
//!
//! The recorded picks were made without seeing this predictor's guesses, so
//! each sequence is simply fed to a fresh reader and its hits are counted.

use std::fs;
use std::path::Path;

use mind_reader::MindReader;

/// Picks per sequence that roughly match one game on the site.
const GAME_LENGTH: usize = 50;

struct Dataset {
    choices: u8,
    sequences: Vec<Vec<u8>>,
}

fn load(path: &Path) -> Result<Dataset, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&text, &path.display().to_string())
}

/// Parses a data file's text; `label` names it in error messages.
fn parse(text: &str, label: &str) -> Result<Dataset, String> {
    let mut choices = None;
    let mut sequences = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        let fail = |msg: &str| format!("{label}:{}: {msg}", i + 1);
        if let Some(comment) = line.strip_prefix('#') {
            if let Some(n) = comment.trim().strip_prefix("n=") {
                let n = n.trim().parse::<u8>().map_err(|_| fail("bad n"))?;
                if n < 2 {
                    return Err(fail("n must be at least 2"));
                }
                if choices.is_some_and(|c| c != n) {
                    return Err(fail("a file can only have one n"));
                }
                choices = Some(n);
            }
            continue;
        }
        if line.is_empty() {
            continue;
        }
        let n = choices.ok_or_else(|| fail("missing `# n=<count>` before the data"))?;
        let picks = line
            .split(',')
            .map(|p| match p.trim().parse::<u8>() {
                Ok(p) if p < n => Ok(p),
                _ => Err(fail(&format!("pick {p:?} is not in 0..{n}"))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        sequences.push(picks);
    }
    let choices = choices.ok_or_else(|| format!("{label}: missing `# n=<count>`"))?;
    Ok(Dataset { choices, sequences })
}

#[derive(Default)]
struct Count {
    picks: usize,
    hits: usize,
}

impl Count {
    fn add(&mut self, hit: bool) {
        self.picks += 1;
        self.hits += usize::from(hit);
    }

    fn rate(&self) -> f64 {
        self.hits as f64 / self.picks.max(1) as f64
    }
}

/// Replays every file and prints one row per file.
pub fn run(paths: &[String]) {
    println!(
        "{:<28} {:>3} {:>6} {:>7} {:>10} {:>7} {:>7} {:>13}",
        "file", "n", "seqs", "picks", "hit rate", "chance", "lift", "first 50 lift"
    );
    for path in paths {
        let path = Path::new(path);
        let data = match load(path) {
            Ok(data) => data,
            Err(e) => {
                eprintln!("skipping {e}");
                continue;
            }
        };
        let mut all = Count::default();
        let mut early = Count::default();
        for (i, sequence) in data.sequences.iter().enumerate() {
            let mut reader = MindReader::new(data.choices, i as u64);
            for (turn, &pick) in sequence.iter().enumerate() {
                let hit = reader.observe(pick);
                all.add(hit);
                if turn < GAME_LENGTH {
                    early.add(hit);
                }
            }
        }
        let chance = 1.0 / f64::from(data.choices);
        // Normal-approximation margin; picks within a sequence aren't
        // independent, so treat it as a rough guide.
        let margin = 1.96 * (all.rate() * (1.0 - all.rate()) / all.picks.max(1) as f64).sqrt();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        println!(
            "{:<28} {:>3} {:>6} {:>7} {:>5.1}±{:<3.1}% {:>6.1}% {:>6.3}x {:>12.3}x",
            name,
            data.choices,
            data.sequences.len(),
            all.picks,
            all.rate() * 100.0,
            margin * 100.0,
            chance * 100.0,
            all.rate() / chance,
            early.rate() / chance,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_header_comments_and_sequences() {
        let data = parse("# n=3\n# source: test\n\n0,1,2\n2, 2 ,1\n", "t").unwrap();
        assert_eq!(data.choices, 3);
        assert_eq!(data.sequences, vec![vec![0, 1, 2], vec![2, 2, 1]]);
    }

    #[test]
    fn rejects_missing_count_and_out_of_range_picks() {
        assert!(parse("0,1\n", "t").is_err());
        assert!(parse("# n=2\n0,2\n", "t").is_err());
        assert!(parse("# n=1\n0\n", "t").is_err());
    }
}
