# Design: how the system fits together (2026-12-03)

Reader: jb, for review. This explains the parts, what each part needs from
the others, and what each part assumes. The work order and the gates are in
PLAN.md; the measurements are in LEDGER.md.

Status words: **built** = in the repo today. **planned** = in PLAN.md, not
written. Evidence tags: R = read in code or measured; U = not verified;
I = inferred.

## 1. The system in one picture

Production (`lazyfpl/`), run once per gameweek:

    FPL API + vaastav CSVs
         |  populate                                  (fpl update)
         v
    FileRepository: games, prices, model bytes
         |  History
         v
    History: r = player-fixture rows, m = team-match rows
         |
         +--> TeamModel --> TeamShare --> ts_xp ----+
         |                                          v
         +--> form, minutes, team ratings --> Features.matrix (21 columns)
                                                    |
                                      RidgeRegressor (fit in fpl update)
                                                    v
                                 expected_points --> xP[player, week]    (planned: per week)
                                                    |  x availability    (planned, phase 7)
    my-team: squad, sell prices, bank,              v
    free transfers, chips ----------------------> Problem
                                                    |
                         weights: decay, bench  --> plan()               (planned, phase 3)
                         weight, chip reserves,     |
                         kappa                      v
                                                  Plan --> console, decisions.jsonl

Research (`research/`), run by hand:

    fplcache snapshots + vaastav --> harness forecast (same recipe)
                                           |
                                           v
    season replay, week by week --calls--> plan()      (the shipped code)
                                           |
    real points, real rules -------------> scoreboard.json <-- ranklines.json

Two facts carry the design:

1. **The forecast and the planner meet at one array.** The forecast ends at
   `xP[player, week]`. The planner starts there. Neither knows how the
   other works.
2. **The replay calls the shipped planner.** So the scoreboard measures
   the code that makes the real decision, not a research copy of it.

## 2. Components

| # | Component | Where | Takes | Gives | Status |
|---|---|---|---|---|---|
| 1 | Data load | `application/populate.py:93` | FPL API, vaastav | games, prices | built |
| 2 | History | `domain/history.py:69` | games | arrays `r`, `m`, as-of counters | built |
| 3 | Team model | `domain/team_share.py:117` | `m` | goals for and against per fixture | built |
| 4 | Team-then-share | `domain/team_share.py:202` | 3, `r` | `ts_xp` per player-fixture | built |
| 5 | Features | `domain/features.py:148` | 2, 4 | 21 columns per player-fixture | built |
| 6 | Ridge | `adapters/ridge_regressor.py:19` | 5, real points | points per player-fixture | built |
| 7 | xP | `domain/prediction.py:85` | 5, 6, fixtures | today: one sum over 3 weeks; planned: `xP[player, week]` | built, changes |
| 8 | Availability | `prediction.available`, applied in `usecases.with_xp` | the chance of playing from `fpl update` (`chance_of_playing_next_round`, else by `status`) | `xP_gw` times 1 − (1 − chance) × ρ | built (T7.2) |
| 9 | Manager state | `adapters/fpl_team.py:124`, `:139` | FPL API | squad, sell prices, bank, free transfers | built; chips planned |
| 10 | Planner | `domain/planner.py` (working name) | 7, 9, weights | `Plan` | planned |
| 11 | Solver | `scipy.optimize.milp` (HiGHS), called from `domain/planner.py` | matrices from 10 | 0/1 answer | planned |
| 12 | Rank lines | `research/pipeline/ranklines.py` (sample), `research/pipeline/rankreport.py` (lines) | FPL API manager histories | points of the 1% line per season, `research/results/ranklines.json` | built |
| 13 | Scoreboard | `research/pipeline/season.py` | harness forecast, 10, real points, 12 | edge to the line | planned; prototype `scratch/season_sim.py` built |
| 14 | Forward log | `fpl team`, `fpl log` | 10, live results | real-season record | planned |

Today's 10 is three pieces that phase 3 deletes: `domain/optimizer.py`,
`domain/transfer.py` and `squad.best_lineup` (`domain/squad.py:30`).

## 3. The forecast chain (built)

**History (2).** Two tables. `r` has one row per player per fixture
(minutes, points, price, ownership, kickoff). `m` has one row per team per
match (goals, xG). Every lookup is "rows that kicked off before time t"
(`count_before`, `history.py:165`). This one rule is why training and
prediction cannot see the future.

**Team model (3).** Per team: an attack and a defence rating, each an
exponentially weighted mean of its past matches (half-life 20 matches),
pulled towards the league mean by 5 prior matches. Input per match is
0.5 x xG + 0.5 x goals. Expected goals for a fixture = venue mean x
attack(team) x defence(opponent) (`rates`, `team_share.py:183`).

**Team-then-share (4).** A model in its own right, used as one feature.
Per player-fixture it adds nine point components (`compute`,
`team_share.py:308`): appearance, goals, assists, clean sheet, goals
conceded, saves, bonus, defensive contribution, misc. Goals and assists =
team goals x the player's share. Minutes = a weighted mix of his last 3
rows. The sum is `ts_xp`.

**Features (5).** 21 columns (`prediction.py:20`):

| Group | Columns | Source |
|---|---|---|
| Form | `pts_ew12`, `mn_ppa12` | his points, weighted to recent |
| Minutes | `min_ew1`, `min_ew3`, `mn_app5`, `mn_start5`, `mn_long5`, `mn_since`, `mn_seas` | his minutes history |
| Market | `mn_value`, `mn_logsel` | price and ownership of his last row |
| Fixture | `home`, `team_gf_10`, `team_ga_10`, `opp_gf_10`, `opp_ga_10` | team-match rows |
| Position | `pos_GKP`, `pos_DEF`, `pos_MID`, `pos_FWD` | the fixture |
| Structure | `ts_xp` | component 4 |

**Ridge (6).** One linear model for all players. Columns are
standardised, a missing value becomes the training mean, penalty 1.0. It
is refitted on every `fpl update` from all eligible past rows
(`usecases.py:101`). Dev error: MSE 6.903 (R, LEDGER).

**xP (7).** For each upcoming fixture of a player: build the feature row,
predict, sum. Two details matter downstream:

- All fixtures in the window use features **as of the first kickoff**
  (`prediction.py:121`). The week-3 forecast uses today's form and
  minutes.
- A player with no appearance in his team's last 5 matches is outside the
  model (`active`, `prediction.py:51`). He gets `max(ts_xp, 0)` and
  the flag `estimated`. A player with no played game gets no xP.

**Planned change to 7:** group the sum by (player, gameweek) at
`prediction.py:128`, so the output is a matrix. Phase 5 adds one fitted
model per week-ahead (1 to 8) instead of one model for all weeks.

## 4. The planner (built, phase 3)

One mixed-integer program over the next T gameweeks. Full list of
variables, constraints and the objective: PLAN.md section 4.

- **Input `Problem`:** `xp[player, week]`, `position`, `team`,
  `buy_price`, `sell_price`, `owned`, `bank`, `free_transfers`,
  `rules`, `weights`.
- **Output `Plan`:** per week: squad, XI, bench order, captain, vice,
  buys, sells, hits, expected points.
- **Only week 1 of the plan is acted on.** Next week the tool is run
  again with new data and plans again. Weeks 2 to T exist so that week 1
  does not sell a player who is needed later.
- **No split:** `planner.py` builds the matrices with numpy and calls
  `scipy.optimize.milp` itself. scipy is a library, as numpy is; a
  solver port would only serve a swap nobody needs (decision D12).
- **Later phases add terms, not components.** Chips (phase 4) are extra
  0/1 variables. Play against the field (phase 6) is one extra linear
  term per picked player.

## 5. Evaluation (planned, prototype built)

- **Replay.** For each past gameweek: forecast from data before the
  deadline, call `plan()`, apply week 1, score with real points and the
  real auto-sub and vice-captain rules, carry squad and bank to the next
  week.
- **Two ways to value a decision.** Realised points: unbiased, noisy.
  Yardstick: value the picks with one fixed forecast; no noise, but the
  model grades itself. A change counts only when both agree.
- **Edge to the line.** Season total minus that season's top-1% line
  from component 12. This is the number the target is stated in.
- **Forward log (14).** Decisions written before each deadline, scored
  after. It is the only test on data nobody has seen.

## 6. Who depends on whom

| If this changes | This must be redone | Why |
|---|---|---|
| `FEATURES` list | `fpl update` | the stored model checks its column count (`ridge_regressor.py:43`) |
| Team model or `ts_xp` | refit ridge; rerun scoreboard | `ts_xp` is a ridge input |
| Forecast (any of 3 to 8) | retune planner weights; rerun scoreboard | decay, bench weight, chip reserves and kappa are tuned against one forecast |
| Planner objective or rules | rerun scoreboard; chip reserves | reserves come from replays of the planner |
| Chip reserves | nothing upstream | leaf |
| Rank lines | scoreboard table only | they are a constant per season |
| FPL rules (scoring, chips, transfers) | scoring tables in 4, `rules` in 10, replay scoring in 13 | three places hold rules |

No dependency runs backwards: the forecast never reads a planner output,
and the planner never reads history.

**One hidden coupling (R).** The forecast exists twice: `research/harness/`
(used by the replay) and `lazyfpl/domain/` (used by the tool; a port of
the first). The two matched to 1.19e-12 when ported (LEDGER.md, Phase 4).
No standing test compares them; T2.3 compares picks with production on
20 cutoffs instead (decision D8). So "the scoreboard measures what ships"
holds for the planner, and for the forecast as long as T2.3 passes.

## 7. Assumptions

Each row: the assumption, where it enters, what is known, what happens if
it is false.

### Forecast

| # | Assumption | Enters at | Evidence | If false |
|---|---|---|---|---|
| F1 | Today's form and minutes are valid for all weeks in the window | 7, `prediction.py:121` | Per-week models changed the yardstick by +0.04 and -0.16 at 3 weeks (R). At 6 weeks today's forecast loses 2.24 per GW against 3 weeks (R) | Long plans chase stale form. Phase 5 tests this |
| F2 | One linear model fits every position and price band | 6 | MSE 6.903; public forecasts sit at the noise limit (R, PRIOR-ART section 10) | Small loss; no known model does clearly better |
| F3 | Goals are Poisson with rate attack x defence x venue | 3 | Template from AIrsenal (R). Ratings are not corrected for opponents faced (shortcut, `team_share.py:163`) | Early-season ratings are off |
| F4 | A player's minutes follow his last 3 rows | 4 | Perfect knowledge of who plays is worth +1.8 to +1.9 per GW (R, ceiling) | Injured and rotated players are overrated. Phase 7 |
| F5 | Injury news enters only through the availability rule | 7, 8 | Built in T7.2. In the replay the rule adds 0.730 points a gameweek (SE 0.244; LEDGER.md row "availability rule in the replay"). The fitted flags model was not adopted (R) | The flag is as old as the last `fpl update` |
| F6 | Scoring rules per season are constants in code | 4, `team_share.py:27-35` | Goalkeeper goal and defensive-contribution changes are coded (R) | A new rule needs a code change before the season |
| F7 | Inactive players can be valued by `max(ts_xp, 0)` | 7 | Not measured (U) | Returning players are mispriced |
| F8 | The research forecast equals the production forecast | section 6 | Equal to 1.19e-12 when ported (R, LEDGER.md Phase 4); no standing test. T2.3 compares picks with production on 20 cutoffs | Scoreboard numbers do not transfer to the tool |

### Planner

| # | Assumption | Enters at | Evidence | If false |
|---|---|---|---|---|
| P1 | Maximising the sum of expected points is the goal | objective | True for points. Not true for rank when behind or ahead of the line (I) | Phase 6 changes the objective |
| P2 | Players' points add up; no shared risk | objective | Two defenders of one team share a clean sheet (I). Not measured | Risk is hidden, mean is unaffected |
| P3 | xP is treated as certain; weekly re-planning absorbs the error | rolling horizon | With one transfer a week, path spread is sd 2.64 per GW (R) | Plans over-commit to later weeks. Decay limits this |
| P4 | Prices stay fixed over the horizon | bank constraint | Not measured (U) | A planned buy can become unaffordable |
| P5 | A player bought in the plan sells at his buy price | bank constraint | Marked shortcut in PLAN.md | Small error on buy-then-sell inside T weeks |
| P6 | One bench weight stands in for auto-substitution | objective | Bench weights 0 to 0.4: no resolvable effect (R) | Bench is under- or over-funded |
| P7 | Vice and bench order do not change the best squad | post-solve | Follows from P6 (I) | Small |
| P8 | Nothing matters after week T | objective | Value of a banked transfer: no resolvable effect (R) | Transfers are spent too early near the horizon |
| P9 | Not in force: no player filter was built. On 12 recorded problems it saved no time at 80 to 150 kept players (R, LEDGER.md row "scoreboard: planner") | | | |
| P10 | A 0.1% solver gap is close enough | solver option | Not compared with gap 0 (U) | Second-best plan shown as best |
| P11 | Sell prices, bank and free transfers are known | `Problem` | Only with `fpl login`. The public team pages return none of the sell prices and no free-transfer count (R; the public source was deleted in T3.4c) | Decided (D7): `fpl team` stops without login and says to run `fpl login` |

### Chips and field (later phases)

| # | Assumption | Enters at | Evidence | If false |
|---|---|---|---|---|
| C1 | A chip's weekly gains in other seasons predict this season | reserve value | 2025-26 has two chip sets; earlier seasons one (R for 2025-26, U for earlier) | Chips played too early or held too long |
| C2 | Overall ownership describes the managers to beat | phase 6 term | `selected_by_percent` is all managers; top-1% managers pick differently (I) | The term protects against the wrong field |
| C3 | Players' surprises are independent | phase 6 variance | Same as P2 | Spread is underestimated |

### Evaluation and target

| # | Assumption | Enters at | Evidence | If false |
|---|---|---|---|---|
| E1 | 3.5 past seasons represent future seasons | scoreboard | Rules changed in 2024-25 and 2025-26 (R) | Past edge does not carry over |
| E2 | The 16 seeded paths show spread from the starting squad, not season luck | scoreboard | By construction | Luck must be read across seasons: 3.5 samples |
| E3 | 5,000 sampled managers locate the 1% line | rank lines | 27 to 55 sampled managers are inside the 1% line per season (R, DATA.md section 7) | The line has a wide error |
| E4 | The edge to the line is roughly normal, seasons independent | target formula, mean >= 1.645 x sd | Not testable on 3.5 seasons (I) | The 95% figure has no support either way |
| E5 | Replay prices and squad at each deadline match what a manager could do | replay | Today's prototype uses a wrong price and sell rule (R); phase 2 fixes it | Totals are too high |
| E6 | The model holdout stays unread | all | PROTOCOL.md | A leak would void the model's test |
| E7 | 95% of seasons in the top 1% is reachable | goal | A top-1% manager repeats 9.4% of the time at correlation 0.42 (I, reviewer) | The plan can raise the chance; it cannot show 95% |

### Operation

| # | Assumption | Enters at | Evidence | If false |
|---|---|---|---|---|
| O1 | `fpl update` runs after the last match and before the deadline | 1 | README | Stale form, old prices |
| O2 | News between the run and the deadline is ignored | 7 | By construction | A late injury is missed |

## 8. Tuned numbers and where they come from

| Number | Value | Source |
|---|---|---|
| Ridge penalty | 1.0 | `ridge_regressor.py:16`; frozen by research rung R4 |
| Team half-life, prior | 20 matches, 5 matches | `team_share.py:38-39`; prior from AIrsenal |
| xG weight | 0.5 | `team_share.py:37`; not tuned |
| Active window | 5 team matches | `prediction.py:44` |
| Horizon T | 3 today | `conf.py:31`; phase 5 tests 6 |
| Decay | to tune from {0.75, 0.84, 0.9, 1.0} | phase 5, leave one season out |
| Bench weight | 0.1 in the prototype | no resolvable effect (R) |
| Hit cost | 4 | game rule |
| Chip reserves | to tune | phase 4, leave one season out |
| Kappa | to tune from {0, 0.01, 0.02, 0.05} | phase 6, leave one season out |
| Availability rho | 1.0, 0.6, 0.5 | fixed rule from the earlier flags work (LEDGER) |

## 9. Not modelled

Price changes; points of the bench beyond one weight; correlation between
players; rivals in mini-leagues; news after the run; the manager's own
overrides (`--add`, `--exclude` stay as hard constraints).

## 10. Architecture rules (decided 2026-12-03, D12 in MASTER.md)

The repo keeps its ports-and-adapters layout. A web interface, if it
comes, is one more caller of the use cases.

    cli.py     web (later)          research replay
        \        |                       |
       application/usecases.py           |     returns values, prints nothing
                 |                       |
              domain/   <----------------+     pure: forecast, planner (numpy, scipy)
                 ^
              adapters/                        FPL API, files, ridge

1. **`cli.py` only formats.** Today `squad` runs the search itself
   (`lazyfpl/cli.py:87`) and `players` calls `best_lineup`. After phase
   3 one use case returns a `Plan`.
2. **`Problem` and `Plan` are plain frozen data** of ids and numbers,
   so they turn into JSON. The forward log, the golden tests and a web
   page read the same object.
3. **Rules and tuned numbers are values.** One `Rules` object is used by
   the planner and by the replay scoring. One `Weights` object holds
   decay, bench weight, chip reserves and kappa.

Two facts for a later web interface: a 6-week solve took 2 to 18 s in
the prototype, so a page shows a stored plan or starts a job; and the
saved login token can act on the FPL account, so the interface stays
local and single-user unless access control is designed first.
