# Evaluation protocol (frozen 2026-12-01)

This protocol decides whether a model change is adopted. It was agreed
with jb on 2026-12-01, after a review of the early scratch tests
(EVIDENCE.md §0). Change it only by a dated amendment at the end of this
note, never in place.

## 1. Data and splits

- **Source:** vaastav CSVs, 2020-21 to 2026-27 (DATA.md). Every
  registered player is kept, including those who left the league.
  Seasons are joined on the player `code`.
- **Development:** cutoffs GW6-38 of 2022-23, 2023-24 and 2024-25.
  Training rows start in 2020-21.
- **Rule-change development:** 2025-26 GW1-19. Only R6 uses it.
- **Holdout:** 2025-26 GW20-38 plus 2026-27 GW1-10. It is scored once, by
  the frozen winner, in Phase 3. The harness refuses holdout cutoffs
  unless it gets `--holdout` and `research/results/final_spec.json`
  exists.

## 2. What is predicted

- **Unit:** one player-gameweek. At the deadline of GW g (its first
  kickoff), predict the points of GWs g, g+1 and g+2 (h = 1, 2, 3).
- **Doubles:** sum the fixtures. A team blank: the prediction is 0 and the
  row is left out of the metrics.
- **Players who left or have no row:** the target is 0, and the row is
  kept.
- **Population:** players whose team plays in the target GW and who
  appeared in at least 1 of their team's last 5 matches before the
  deadline.
- **Reported subset:** regulars, mean minutes ≥ 60 over the last 3 rows.

## 3. Leakage rules

- **Time:** features use only rows that kicked off before the deadline.
  Normalisation and hyperparameters are fitted inside the training
  window.
- **Price and ownership:** taken from the previous gameweek's row.
- **Banned sources:** `teams.csv` strength or position, FDR, and
  `players_raw` snapshot fields. All are end-of-season snapshots
  (DATA.md §4).
- **Position:** from the target season.

## 4. Metrics

- **Primary:** MSE over player-GW rows, h = 1..3. MSE is the proper
  scoring rule for a mean.
- **Secondary:**
  - within-position Spearman on 3-GW sums;
  - squad-pick capture: top 2 GKP, 5 DEF, 5 MID, 3 FWD by predicted 3-GW
    points, as a share of the hindsight-best gain over the pool mean;
  - calibration slope per position (h = 1);
  - top-decile bias (h = 1);
  - actual points of the top-1 h = 1 pick (the captain);
  - RMSE by OpenFPL return category, h = 1: Zeros (did not play), Blanks
    (played, ≤ 2), Tickers (3-4), Haulers (≥ 5) (PRIOR-ART.md §1).
- **Yardsticks on every report:**
  - B0, the mean points of the last 10 rows per fixture;
  - the noise ceiling (EVIDENCE.md §5);
  - OpenFPL's published category RMSE, informative only, because the
    windows differ.
- **Significance:** Diebold-Mariano on the per-cutoff mean loss
  difference, with Newey-West variance at lag 2 (the horizons overlap).
  Up to 3 variants per rung, with Holm correction.

## 5. Adoption rule

A change replaces the current best only if all of these hold against it:
1. one-sided p < 0.01;
2. MSE drops by at least 0.5%;
3. Spearman drops by no more than 0.01;
4. calibration slope is in [0.9, 1.1] for every position;
5. top-decile |bias| ≤ 0.3;
6. capture drops by no more than 1 point.

A tie keeps the simpler model. Each rung is one script whose docstring
states the hypothesis, the variants and the comparison. That docstring is
written before the first run and never edited.

## 6. Ladder

Each rung's baseline is the previous winner.

- **R0 – Harness and power.**
  - Reproduce the old ridge on the old pool: RMSE3 5.834 ± 2%
    (EVIDENCE.md §3).
  - Score B0 and B1 (the pooled ridge) on the clean pool.
  - A/A test: get the minimum detectable effect (MDE = 2.8 × SE).
  - Train on all players vs live players only.
  - An injected-leak self-check must show a large gain.
- **R1 – Leak-free team ratings.** As-of EWMA goals and xG for and
  against, instead of `teams.csv` strength. Pass = non-inferior (MSE
  upper CI < +0.5%), because it removes a leak.
- **R2 – Minutes model.** P(appear) and P(60+); xP = P × E[pts | plays].
  Availability flags have no history, so they are out of scope.
- **R3 – Underlying stats.** EWMA per-90 xG, xA, xGC, threat,
  creativity, BPS and bonus.
- **R4 – Team then share.** Team Poisson rates, plus each player's share
  of team goals and assists shrunk to position priors, scored by the FPL
  table (PRIOR-ART.md §2). Tested alone and stacked as a ridge feature.
- **R5 – Learner.** LightGBM (3 configs) against ridge. It becomes a
  dependency only if MSE drops by at least 1%.
- **R6 – Rule change.** On 2025-26 GW1-19:
  - (a) direct points;
  - (b) direct points plus a rules-era flag;
  - (c) a component model with defensive-contribution points.
- **Stop** after two failed rungs in a row, or when the h = 1 Pearson
  reaches 0.9 × the ceiling.
- **Then:** Phase 3 (holdout, once), then Phase 4 (integrate into
  lazyfpl).

## Amendments

### A1-A4 (2026-12-01, after R0, before R1's first run)

- **A1 – Calibration criteria are relative.** Criteria 4 and 5 were
  absolute, and B1 fails them itself: FWD slope 1.13, top-decile bias
  +0.37 (`results/r0.json`). So no change could pass.
  - From R1 on, criterion 4: for every position, |slope − 1| may grow by
    at most 0.05 against the current best.
  - Criterion 5: |top-decile bias| may grow by at most 0.05 against the
    current best.
  - The absolute targets (slope in [0.9, 1.1] for every position, and
    |bias| ≤ 0.3) become a gate before Phase 3. A per-position linear
    recalibration fitted inside each training window may be the final
    step, and counts as a variant.
- **A2 – Power.** The A/A test measures only fit noise (MDE 0.04%), so it
  is not used for planning. Power comes from the SE of real paired
  comparisons. R0 Q4: SE 0.0040, MDE 0.16% of MSE.
- **A3 – Metric details.**
  - Capture sums gains over the picked players, so positions weigh
    2/5/5/3.
  - The top decile is taken per cutoff.
  - Blanks, doubles and opponents come from the final fixture list for
    every model. That is hindsight about postponements, but it is the
    same for every model.
- **A4 – Data-correctness fixes are judged by non-inferiority.** This
  covers removing a leak or a bias, like R1. Pass if the one-sided 99%
  upper bound of ΔMSE stays below +0.5% of the base MSE, and criteria 3
  and 6 hold.
  - Under A4, R0 Q4 passes. All-player training: ΔMSE −0.503%,
    p 2.6e-18. The overall mean bias is −0.008 for all-player training
    and +0.105 for live-only.
  - Live-only training has the smaller top-decile bias (+0.27 vs +0.37),
    but only because all its predictions are too high.
  - Decision: train on all players, and Phase 4 keeps departed players.

### A5 (2026-12-01, after R1, before R2)

- **What R1 measured.** No leak-free variant met non-inferiority against
  B1 (`results/r1.json`). The gap is the value of the banned
  end-of-season `str_*` features. V1 vs B1: ΔMSE +0.328% (99% upper
  bound +0.637%), capture −1.20 pt.
- **`str_*` stays banned (§3).** B1 was only a reproduction baseline.
- **New baseline.** From R2 on, it is V1: ridge on [pts_ew12, min_ew1,
  home, team_gf_10, team_ga_10, opp_gf_10, opp_ga_10, pos_*], dev MSE
  7.006.
- **The stop rule (§6).** R1 does not count toward two failures in a
  row: it measured the value of a leak, not a failed idea.
- **Production-only feature (I).** At prediction time, production has
  FPL's live team strength from `bootstrap-static`. It cannot be
  backtested, because there is no as-of history (like availability
  flags).
- **Data fix.** 2022-23 GW1-15 has zero-filled `expected_goals` (found
  in R1). `data.py` now blanks zero-filled gameweeks before R3/R4 use xG.
  R1's V2/V3 used the zero-filled values. A re-run with them set to NaN
  (not pre-registered, not saved) did not change R1's outcome.

### A6 (2026-12-02, after R5, before R6 finishes and before Phase 3)

- **One extra rung before the holdout.** R7: the minutes hurdle on the
  current best.
  - Why: in R2 the hurdle was the best-calibrated variant (FWD slope 1.00,
    top-decile bias +0.01). It missed adoption against R2 V1 only on
    criterion 2 (−0.331% < 0.5%) and on capture.
  - Its spec is frozen in `harness/r7.py` before its first run. After R7
    the ladder is closed, and Phase 3 runs the frozen winner once.
- **Phase 4 started early.** Integration into lazyfpl began in an isolated
  git worktree while R6 ran. It is speculative: if the holdout fails to
  beat B0, the worktree is discarded. Its model is updated to the frozen
  winner before review.

### A7 (2026-12-02, after R6, before R7 finishes and before Phase 3)

- **One more rung, R8: per-position recalibration.**
  - Why: A1 allows a per-position linear recalibration as the final step.
    R6 showed the base fails the absolute gate on the rulechange cutoffs
    (GKP slope 1.18) and under-predicts DEF by 0.16 per gameweek, and the
    holdout is entirely under the new rules.
  - How it is judged: on the rulechange cutoffs, with non-inferiority
    required on dev. Its spec is frozen in `harness/r8.py` before its
    first run.
- **Then the ladder closes.** The R8 winner is frozen in
  `results/final_spec.json` and Phase 3 runs once.

### A8 (2026-12-02): adding a data source

jb: sources must "serve a real need", and we must be able to correlate
them with existing data. A new source enters the research only when all
of these hold. DATA.md records each check before any rung uses the source.

1. **Need.** It supplies information that a named rung or benchmark needs.
   vaastav and the FPL API cannot supply it, or only measurably worse.
2. **Join.** It joins to vaastav on player `code` (or the season's
   element id), with at least 99% of its players matched.
3. **Agreement.** Fields it shares with vaastav (price, position,
   cumulative points) agree on at least 99% of joined players. DATA.md
   explains every difference.
4. **Timing.** Every value used is stamped before the deadline it
   serves. Gaps, and the snapshot age at each deadline, are measured over
   all deadlines used.
5. **Reproducible.** A fetch script names the exact files and writes them
   into git-ignored `.cache/`.

The first candidate is fplcache (DATA.md §6).

### A9 (2026-12-03, before the first run of T7.1): the availability rule in the replay

- **What is tried.** A third forecast, "rule": the base forecast of a
  player times 1 − (1 − chance) × ρ, with ρ = 1.0, 0.6, 0.5 for the
  gameweek of the deadline, the next and the one after. chance is
  `chance_of_playing_next_round` / 100 in the last fplcache snapshot
  before the deadline; where it is unset, the value `scratch/reeval.py`
  gives for the player's `status`. Nothing is fitted: ρ was picked on the
  dev cutoffs and scored once on the rule-change cutoffs (LEDGER.md rows
  "explore: re-evaluation" and "explore: QA of the probes", −1.94%).
- **Data.** The replay gameweeks of the scoreboard: GW1-38 of 2022-23 to
  2024-25 and GW1-19 of 2025-26. No holdout row or snapshot is read.
- **Run.** The shipped planner without chips, under the scoreboard's
  rules, on 16 paths, once on "base" and once on "rule", paired by seed.
  One run. Its code is fixed before the run.
- **What decides.** The mean paired difference rule − base per gameweek
  must not be negative in realised points, and not negative on the
  yardstick "flags". The yardstick "base" is reported and does not
  decide: a policy that leaves the best pick by "base" loses on "base"
  by construction, so rule 6 of MASTER.md (both yardsticks agree) cannot
  hold for a change of the forecast itself.
- **After a pass.** T7.2 puts the same rule in the tool. The ridge does
  not change and no holdout score is taken; the forward log of the
  shadow team is the check on new data.

### A10 (2026-12-04, before the first run of T5.1): one model per week ahead and a six-week plan

- **What is tried.** A fourth forecast, "far", of six gameweeks. Week h
  ahead comes from its own ridge with the features and λ of
  `final_spec.json`, trained on every row as of the deadline h − 1
  gameweeks before its match (`train_queries`, `scratch/reeval.py`),
  times the availability rule as the tool applies it
  (`prediction.available`: ρ = 1.0, 0.6, 0.5, then 0.5 for every later
  week). The planner plans six gameweeks on "far", week t counting
  decay^t (t from 0), decay from {0.75, 0.84, 0.9, 1.0}. Weeks 7 and 8
  are not tried: the gate of PLAN.md section 6 is on six.
- **Against.** What ships: the planner on three gameweeks of "rule"
  with no decay.
- **Data.** The replay gameweeks of the scoreboard: GW1-38 of 2022-23 to
  2024-25 and GW1-19 of 2025-26. No holdout row or snapshot is read; a
  forecast of 2025-26 has no target after GW19. The players, their
  points and costs and the forecasts "base", "flags" and "rule" must be
  equal to those of the export before this change.
- **Run.** The shipped planner without chips, under the scoreboard's
  rules, on 16 paths paired by seed: the three-week plan once, the
  six-week plan once per decay. A probe first times one path on a few
  gameweeks and prints only the time; if the run would take more than
  three hours in 6 processes, the paths are cut to 8 before the run.
  One run. Its code is fixed before the run.
- **Tuning.** Leaving one season out: a season is scored at the decay
  with the most realised points in the other three seasons.
- **What decides.** Over all gameweeks, each season at its decay: the
  mean paired difference six weeks − three weeks per gameweek must be
  1.0 or more on the yardstick "flags", and must not be negative in
  realised points. The yardsticks "rule" and "base" are reported and do
  not decide: the three-week plan plans on "rule", so a plan on another
  forecast loses on it by construction (as A9).
- **After a pass.** A task puts the six ridges, the six-week plan and
  the decay in the tool, where `fpl team` must still answer within
  30 s. No holdout score is taken; the forward log of the shadow team is
  the check on new data. **After a fail.** Step 2 of PLAN.md section 6
  (team ratings from odds) is the only idea left for this phase.

### A11 (2026-12-04, before any result of T5.1): a smaller run

The run of A10 was started twice and stopped twice before it printed or
stored anything: it needs about 2.5 hours in 6 processes (one six-week
path took about 27 minutes), and jb does not accept a run of that length
(MASTER.md D29). No result of it exists. A10 stands but for these changes:

- **Decays.** {0.84, 1.0}, not four. 0.84 is the decay of the earlier
  exploration (LEDGER.md row "explore: season simulator"), 1.0 is none.
- **Paths.** 3 (seeds 0 to 2), so that the six six-week paths run at
  once. At 16 paths the standard error of the yardstick "flags" was
  0.058 in the run of A9; at 3 paths that is about 0.134, against a gate
  of 1.0.
- **A close result.** If the difference on "flags" lands from 0.7 to
  1.3, nothing is decided: seeds 3 to 7 are run too and the 8 paths
  decide by the rule of A10.
- **The planner.** `plan()` first drops a player who cannot be needed
  in a best plan (`planner._useful`: enough cheaper players of his club
  and position with at least his xP in every week). It is exact, and
  measured 1.22 times faster on 12 captured six-week problems. Both
  plans of the run use it.
