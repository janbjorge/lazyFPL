# lazyFPL: research notes

lazyFPL picks Fantasy Premier League squads and transfers from expected
points (xP). This folder is the knowledge bank for the xP model. It holds:
- what was measured;
- what the literature says;
- which data we use;
- the frozen protocol that every new model is judged by.

Read it before starting a new experiment, and add to it after each one.

## The goal (jb, 2026-12-01)

- **What xP must be.** A calibrated mean per player per gameweek. The
  optimizer sums xP, and the captain is the player with the highest xP.
- **Order of work.** Estimation first. Captaincy, chips and transfer
  planning come after.
- **Method.** One frozen protocol and pre-registered experiments. jb on
  the early, ad-hoc tests: "this feels like wild guessing".

## Where it stands (2026-12-02)

- **Final model.** R4 V2: a pooled ridge on 21 as-of features plus the
  team-then-share expected points (`ts_xp`) (LEDGER.md, `results/final_spec.json`).
- **Holdout, run once** (2025-26 GW20-38 + 2026-27 GW1-10):
  - MSE 6.845, against 7.827 for a 10-game mean (−12.5%, p 4e-19).
  - Against lazyFPL's current network (11.386, on 2025-26): −38.1%.
  - Spearman3 0.570, capture 39.0%, captain points 6.31; calibration
    slopes 0.99-1.05.
- **Phase 4** integrates the model into lazyfpl in a separate git
  worktree.

## Open leads (as of 2026-12-02)

Ideas the next iteration can pick up, each with where it came from.

- **Availability and news.** `chance_of_playing` and news are not in the
  model, because they have no history (DATA.md §4). Players back from
  injury fall outside the population and get only a structural estimate
  (smoke test, LEDGER). Start logging `bootstrap-static` before each
  deadline to build that history (PRIOR-ART.md §7, minutes models).
- **The defensive-contribution component.** `ts_dc` shrinks too hard:
  DEF slope 1.17 and MID 1.44 against actual DC points (R6).
- **GKP calibration in the new-rules era.** Slope 1.18 on rulechange, and
  1.13 on 2026-27 GW1-10 (R6, R8, holdout). Few rows.
- **Early season.** The holdout's 2026-27 part (GW1-10) has slopes about
  1.13 and top-decile bias +0.51.
  - Promoted teams' `team_*_10` ratings never restart (review).
  - The research never scored GW1-5 (PROTOCOL §1).
- **Points distribution per player.** P(blank), P(haul) and intervals,
  for example by simulating the team-then-share model. The spread is
  almost all match luck, not model doubt (LEDGER, explore: ensemble +
  uncertainty). Ensembling the mean gains at most about 0.4%.
- **Captaincy, chips, double gameweeks, multi-week transfers.** Not
  modelled. Season-level value: EVIDENCE.md §7.
- **Ideas that failed** (LEDGER): per-90 underlying stats, the minutes
  hurdle, LightGBM, per-position models, recalibration, pairwise lineups,
  other losses. Reopen one only if new data changes its premise.

## Before the protocol (2026-12-01)

- **The current model.** lazyFPL's per-player tinygrad network does worse
  than a plain 10-game average, and it is badly miscalibrated
  (EVIDENCE.md §1-2).
- **Early tests.** They favoured one pooled ridge model over all players.
  Other losses, team point totals and pairwise lineup effects did not
  help (EVIDENCE.md §3-6).
- **Known defects in those tests.** EVIDENCE.md §0 lists three defects
  that affect them, and PROTOCOL.md fixes them.
- **Next:** rung R0 in LEDGER.md.

## Files

- [PROTOCOL.md](PROTOCOL.md): the frozen evaluation protocol, adoption
  rule and experiment ladder. Judge every model by this.
- [LEDGER.md](LEDGER.md): one row per experiment: question, script,
  result, decision.
- [EVIDENCE.md](EVIDENCE.md): what was measured before the protocol,
  with its defects.
- [DATA.md](DATA.md): sources, columns per season, joins, leaks and
  quirks.
- [PRIOR-ART.md](PRIOR-ART.md): papers and systems for FPL points
  prediction, team models, plus-minus and manager skill.
- `harness/`: the protocol's code (`data.py`, `features.py`,
  `evaluate.py`); `fetch.sh` downloads the data.
- `results/`: one JSON per rung, written by the harness.
- `scratch/`: the scripts behind EVIDENCE.md (pre-protocol, kept for
  traceability).

## Rules

- **Data stays out of git.** `sh research/harness/fetch.sh` fills
  `.cache/model_eval/vaastav/`, which git ignores. Read the CSVs as data
  only: run scripts with `uv run --no-project --with numpy python -I`.
- **Every number names its script or source.** A number without one is
  tagged U.
- **Each rung's spec is frozen.** It goes at the top of the rung's script
  before the first run and is never edited after (PROTOCOL.md §5).
- **The holdout stays untouched** until LEDGER.md opens Phase 3.
- **Notes point to each other** instead of repeating, so nothing has to be
  kept in sync.

## Tags

- **R**: read at the linked source (fetch date given), or measured by a
  tracked script (path given).
- **U**: unverified: a search snippet, a third-party claim or memory.
- **I**: inference.
