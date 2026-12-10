# Human data

Recorded sequences from real people, used by `cargo run --release -p bench -- --data <file>`.
Each file is `#` comment lines (one of them `# n=<choices>`), then one sequence per line as comma-separated zero-based picks.

| File | What it is | Source | License |
|---|---|---|---|
| `digits_1_to_9.txt` | 835 people each writing 200 "random" digits from 1 to 9 | Angelike & Musch (2024), Behavior Research Methods, https://osf.io/xwzup/ | CC BY 4.0 |
| `syllables_7.txt` | 80 sequences of syllables said at random from a 7-item display | Castillo et al. (2024), PLoS Computational Biology, Experiment 2, https://osf.io/dw8ez/ | CC BY 4.0 |
| `rock_paper_scissors.txt` | 244 people playing 300 rounds of rock-paper-scissors against fixed-strategy bots | Brockbank & Vul (2024), Cognitive Psychology, https://github.com/erik-brockbank/rps-bot-manuscript-public | CC0 1.0 |

The files were converted from the original data: rows people flagged as not serious, timed-out rounds, and very short games were dropped. See each file's header for details.
The rock-paper-scissors players were facing bots with fixed patterns, so they are probably more predictable than they would be against this game.
