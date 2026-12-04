# Plan: a solid top-1% finish (rewritten 2026-12-03)

Status: draft for jb. Nothing here is built. Tags: R = read in a file or
measured, with its source; U = not verified yet; I = inferred. Paths are
relative to the repo root.

## 0. What the code does today (R)

The simulator behind every number so far (`research/scratch/season_sim.py`)
does not play like the tool. The tool is weaker in four ways.

- **One xP number per player.** `expected_points` sums the next
  `FPL_LOOKAHEAD` = 3 gameweeks (`lazyfpl/domain/prediction.py:85-128`).
  No per-gameweek value exists.
- **The lineup is picked on that 3-week sum.** `best_lineup` is greedy on
  `xP` (`lazyfpl/domain/squad.py:30-45`). A player with a blank this
  week and two good weeks after can start.
- **Transfers are ranked by the squad's xP sum**, bench included, not by
  the XI (`lazyfpl/application/usecases.py:296-306`).
- **No captain, vice, bench order, chips or injury flag.** `rg` finds
  none of `captain`, `chips`, `chance_of_playing` in `lazyfpl/`.

The simulator's MILP picks per gameweek and names a captain. So its
63.30 points per GW is a ceiling for the model, not the tool's level.

## 1. Target and how it is scored

- **Goal (jb):** top 1% in 95% of seasons. Reported as the chance of a
  top-1% finish with an interval (decision D4).
- **Final metric:** season total minus that season's real top-1% line
  ("edge to the line"), per season and per path.
- **Target as a formula:** mean edge ≥ 1.645 × sd of the edge.
- **Only direct data today (R, `season_sim_policies.json`):** the MILP
  bot against the average manager over GW6-38, no chips: +326, +229,
  +464. Mean 340, sd 118, three seasons. The line itself is not
  measured (U).
- **Status:** unknown until phase 2 prints it. The reviewer's check: with
  season-to-season correlation 0.42, a top-1% manager repeats 9.4% of
  the time (I). 95% is far outside what managers do.

Rules for all phases:

- A change is judged by the phase 2 scoreboard: both yardsticks and the
  paired paths must agree. One path decides nothing (path sd 2.64 per
  GW, R).
- Every tuned number (decay, threshold, penalty) is tuned
  leave-one-season-out: fitted on the other seasons, scored on the one
  left out.
- The model holdout stays closed. Replays use 2022-23, 2023-24, 2024-25
  and 2025-26 GW1-19 (`CUTOFF_KINDS`, `research/harness/evaluate.py:31-35`).
- Phases that change the model or the objective get a PROTOCOL.md
  amendment before the first run.

## 2. Phase 1: the real rank lines

**Why:** the 2,512 line is a search snippet. Every later gate needs the
line of each season.

**Source (R, checked live 2026-12-03):** `GET {API}/entry/{id}/history/`
returns `past: [{season_name, total_points, rank, rank_percentage}]`,
`current: [{event, points, total_points, overall_rank, percentile_rank,
bank, value, event_transfers, event_transfers_cost, points_on_bench}]`
and `chips: [{name, time, event}]`.

**Build:** `research/pipeline/ranklines.py`.

1. Draw 5,000 entry ids uniformly from 1 to `total_players` with a
   fixed seed. Fetch each history at 5 requests a second (about 17 min).
2. Keep only the fields above. Store no id and no name. Write
   `.cache/model_eval/managers/history.jsonl`.
3. Per past season: sort the (rank, points) pairs; interpolate the
   points at `rank_percentage` = 1, 5 and at rank 10,000.
4. From `current` and `chips`: the weekly score of managers now in the
   top 1%, their hits, bench points and chip weeks (2026-27 only).
5. Repeat table: of the managers in the top 1% of season s, the share
   in the top 1%, 5% and 10% of season s+1. This answers the "same
   managers every year" question with data.

**Output:** `research/results/ranklines.json` and a DATA.md section:
season, managers, line 1%, line 5%, line 10k, sample size near each
line, repeat shares, season-to-season correlation.

**Checks:** points fall as rank rises in every season; the sample's best
total is at most the known winner (2,810 in 2024/25, 2,799 in 2023/24);
the correlation is near the published 0.42.

**Not a holdout read:** these are manager totals, not player rows.

**Size (I):** about 120 lines, one run. No gate; it is data.

## 3. Phase 2: the scoreboard

**Why:** the simulator skips GW1-5, uses a wrong price and sell rule,
has no 2025-26, and does not replay the tool's own rule.

**Build:** promote the simulator to `research/pipeline/season.py`.

1. **Gameweeks.** Add cutoffs for GW1-5 of the three dev seasons, built
   like `evaluate.py:54` and passed through `Lab(cuts=...)`
   (`scratch/reeval.py:205`). Add the `rulechange` kind (2025-26
   GW1-19) with `load_snaps({"2025-26": 19})`.
2. **Prices.** Buy at the snapshot's `now_cost` at the deadline. Sell at
   buy + half the rise, rounded down (`transfers_sell_on_fee` 0.5, R).
3. **Transfers.** Banked transfers capped at 2, and at 5 from 2024-25
   (`max_extra_free_transfers` 4, R). Hits at −4.
4. **Two policies.**
   - `milp`: today's `solve()`. Phase 3 replaces it with the shipped
     planner.
   - `tool`: the tool's rule today, rebuilt in about 40 lines: xP
     summed over 3 weeks, best single transfer by squad-sum gain, greedy
     lineup, captain = highest sum. Checked against
     `lazyfpl.domain.transfer.transfer` and `squad.best_lineup` on 20
     cutoffs. It is the baseline the planner must beat.
5. **Paths.** 16 per season: the first squad is solved on xP plus seeded
   noise (sd 0.3), then the policy runs unchanged. This replaces the 8
   start weeks, which cannot cover a full season.
6. **Columns per (policy, season, path):** total, edge to the average
   manager, edge to the 1% line, value on yardstick `base`, value on
   yardstick `flags`.

**Output:** `research/results/scoreboard.json` and this table:

| Policy | Season | Mean total | Mean edge to line | Sd over paths | Share of paths above the line |
|---|---|---|---|---|---|

Plus one line: mean edge over seasons with a 95% interval (t over the 4
season values, the half season counted as a whole one), and the edge the
target needs.

**Checks:** with the old rules the `milp` policy still gives 6,203
points over the 98 dev gameweeks (R, `season_sim_rules.json`); the
auto-sub selftest passes.

**Go/no-go (jb decides, I report):** the table shows how far `tool` and
`milp` are from the line. If the `milp` mean edge is below zero, top
1% needs more than the tool can be given by phases 3 and 4.

**Size (I):** about 250 changed lines; one run under 30 minutes.

## 4. Phase 3: a new optimizer, built from zero

jb (2026-12-03): the old design need not be kept. So the squad search,
the transfer search and the lineup rule are replaced by one planner. The
simulator and the tool run the same code, so what is measured is what
ships.

**What it is:** one mixed-integer program over the next T gameweeks. It
plans this week's moves and the later weeks' moves together.

**Module:** `lazyfpl/domain/planner.py` (working name; jb picks).

    plan(problem: Problem) -> Plan

- `Problem` (frozen, keyword-only): `xp[player, week]`, `position`,
  `team`, `buy_price`, `sell_price`, `owned`, `bank`,
  `free_transfers`, `rules` (squad 2/5/5/3, XI limits, 3 per team,
  hit 4, most banked transfers), `weights` (decay, bench weight).
- `Plan`: one `Week` per gameweek with `squad`, `xi`, `bench` (in
  order), `captain`, `vice`, `buys`, `sells`, `hits`, `expected`.

**Variables, per player p and week t:** squad `s`, lineup `x`, captain
`c`, buy `b`, sell `o` (all 0/1). Per week: hits `h`, free transfers
`f`, bank `v`.

**Constraints:**

- Squad flow: s[p,t] = s[p,t−1] + b[p,t] − o[p,t]; week 0 starts from
  `owned`.
- Squad: 15 players, 2/5/5/3, at most 3 per team.
- Lineup: 11 players, 1 keeper, 3-5 DEF, 2-5 MID, 1-3 FWD, x ≤ s.
- Captain: one per week, c ≤ x.
- Bank: v[t] = v[t−1] + Σ sell × o − Σ buy × b, v ≥ 0.
- Transfers: Σ b[·,t] ≤ f[t] + h[t].
- Banking: f[t] ≤ f[t−1] − Σ b[·,t−1] + h[t−1] + 1, f[t] ≤ the cap.

**Objective:** Σ over weeks of decayᵗ × (XI xP + captain xP + bench
weight × bench xP) − 4 × hits.

**After the solve:** vice = second-highest xP in the XI; bench in xP
order, keeper last.

**Solver:** `scipy.optimize.milp` (HiGHS). New runtime dependency:
scipy. `planner.py` builds the matrices with numpy and calls the solver
itself (decision D12: no solver adapter).

**Measured (R, throwaway prototype on three dev cutoffs, gap 0.1%):**

| Weeks planned | Players | Solve time |
|---|---|---|
| 3 | about 400 (all) | 0.8 to 1.2 s |
| 6 | about 400 (all) | 6 to 57 s |
| 6 | about 160 (filtered) | 2 to 18 s |

The filter keeps owned players, the top 150 by xP over the horizon and
the 3 cheapest per position. It gave the same objective in all three.

**Known shortcuts, each to be marked in the code:** a player bought
inside the plan sells at his buy price; one bench weight for all bench
slots (bench weights from 0 to 0.4 showed no resolvable effect, R).

**Also needed:**

1. `prediction.expected_points` returns xP per gameweek: the
   `np.bincount` at `prediction.py:128` groups by (player, gameweek).
   `Player` gets `xP_gw: tuple[float, ...]`.
2. `fpl team` prints this week's transfers, XI, bench order, captain
   and vice, then one line per later week of the plan. `--top N` gives
   N different first-week moves: solve again with the earlier answers
   excluded.
3. `fpl squad` calls the same planner with nothing owned.

**Deleted:** `domain/optimizer.py`, `domain/transfer.py`,
`squad.overall_xP` and `best_lineup`, and in `usecases.py`:
`lineup_pool`, `transfer_pool`, `best_transfers`, `transfer_hit`,
`_candidate`, `CANDIDATES`, `MIN_XP_PER_GW`. Their tests go with
them; `tests/golden/*.txt` are regenerated.

**Tests (real solver, no mocks):**

1. On a 20-player toy pool, the planner's optimum equals brute force.
2. Every plan obeys budget, 3 per team, formation and the transfer
   count.
3. A player with a blank this week does not start.
4. A hit is taken only when it gains more than 4 points.

**Gate:** in the scoreboard, policy `planner` (this code) beats policy
`tool` (today's rule) by ≥ 1.0 per GW on both yardsticks, and
`fpl team` answers within 30 s.

**Size (I):** about 300 new lines, about 600 deleted, plus tests.

**Built (2026-12-03), where it differs from the text above:**

- The bank is one row a week on the squad, with no sell or bank
  variables, and the XI and captain variables are continuous. The
  optimum is the same; a solve is about twice as fast (LEDGER.md row
  "scoreboard: planner").
- No player filter. On 12 recorded problems of about 400 players it
  saved no time at 80, 120 or 150 kept players, and lost points at 40.
- Decay is 1.0 and the horizon is `FPL_LOOKAHEAD` (3) until phase 5.
- `--top N` was not built (MASTER.md D19). `--include` replaces
  `--add` on `fpl team`; `--transfers` is gone: the planner decides.
- `_candidate` and `MIN_XP_PER_GW` stay: `fpl players --differential`
  uses them. `domain/squad.py` went as a whole, and so did the public
  team source (D7).
- `Problem.players` is a tuple of `Candidate` (id, position, team, xP
  per week, buy price, sell price or None), and `Problem.include`
  holds the players the first week's squad must have.
## 5. Phase 4: chips inside the planner

**Why:** the line includes the field's chips. The napkin says about 42
expected points per set (R), but it chose weeks with knowledge of later
forecasts, so that number is too high.

**Rules per season (DATA.md section 8, T4.0):**

| Season | Wildcard | Free hit | Bench boost, triple captain | Free transfers after a wildcard or free hit |
|---|---|---|---|---|
| 2022-23 | 2: GW2-16, GW18-38 (I) | 1: GW2-38 | 1 each: GW1-38 (I) | 1 (R) |
| 2023-24 | 2: GW2-20, GW21-38 (I) | 1: GW2-38 | 1 each: GW1-38 (I) | 1 (R) |
| 2024-25 | 2: GW2-19, GW20-38 (R) | 1: GW2-38 (R) | 1 each: GW1-38 (R) | as before the chip (R) |
| 2025-26 | 2: GW2-19, GW20-38 (R) | 2: GW2-19, GW20-38 (R) | 2 each: GW1-19, GW20-38 (R) | as before the chip (I) |

One chip a gameweek. Not modelled: the assistant-manager chip of
2024-25; the rule that a free hit cannot be played in both GW19 and
GW20 of 2025-26 is the caller's to keep.

**In the planner (T4.1):** `Problem.chips` holds the chips in hand, each a
`Chip(kind, weeks, reserve)`: the planned weeks in which it may be
played, and its reserve. One 0/1 variable per chip and week; a chip at
most once, a week at most one chip. `Week.chip` names the chip played.

- Triple captain: the captain's xP counts a third time in that week.
- Bench boost: the bench counts in full in that week.
- Wildcard: that week's buys are free.
- Free hit: that week is played by a squad of its own, bought with the
  bank plus what the held squad raises; the held squad makes no
  transfer and the next week starts from it.
- After a wildcard or free hit the next week has the free transfers of
  before (`Rules.chip_keeps_free`), or 1 under the rules before 2024-25.

**When to hold:** a played chip takes its reserve off the objective, so
it is played only where it gains more than it should fetch later. The
reserve is a quantile of that chip's weekly gain in the other seasons'
replays, tuned leave-one-season-out. When the chip's window ends inside
the plan, its reserve is zero.

**Tests:** the brute force of the planner tests is extended to chips:
every squad, every way to play the chips in hand, over 1 and 2 weeks.
The tests are written by one worker and the program by another.

**Tasks:**

1. T4.1: chips in `planner.py` (contract, the brute-force tests, the
   program).
2. T4.2: `adapters/fpl_team.py` reads the chips in hand from
   `my-team/{entry}/` (U: field shape, needs one real response);
   `fpl team` and `fpl shadow` pass them and print the chip played; the
   shadow team's `Decision` gets a chip field.
3. T4.3a: the replay engine plays chips by the real rules of each
   season (the table above; in 2025-26 GW16 every manager's free
   transfers were topped up to five).
4. T4.3b: the policy passes the chips in hand, reserves are tuned
   leaving one season out, and the scoreboard is run.

**Gate:** realised edge to the line rises by ≥ 20 points per set, paired
against the planner without chips, with its SE.

**Size (I):** about 150 lines in the planner plus tests; the replay and
the tuning about as much again.
## 6. Phase 5: forecasts four to eight weeks out

**Why:** with perfect forecasts, planning 6 weeks beats 3 by 5.13 per GW
(a ceiling). With today's forecasts it loses 2.24; with one model per
horizon and decay 0.84 it gains 0.42 (R). The reviewer expects about 39
points a season at best (I).

The horizon T and the decay are parameters of the planner, so this
phase changes forecasts only.

**Step 1, no new data:** one model per horizon 1 to 8
(`train_queries`, `scratch/reeval.py:188`), decay from {0.75, 0.84,
0.9, 1.0} tuned leave-one-season-out. `TeamModel.rates` already rates
any future fixture (`research/harness/team_share.py:159`).

**Gate 1 (PROTOCOL.md A10):** 6 weeks beats 3 by ≥ 1.0 per GW on the
yardstick "flags", and is not negative in realised points. The
yardsticks "rule" and "base" are reported only: the three-week plan
plans on "rule", so another plan loses on it by construction. If it
fails, step 2 is the only remaining idea; if step 2 is blocked, the
phase ends.

**Step 2, odds:**

1. Files `E0.csv` for 2020-21 to 2024-25, and 2025-26 cut at the GW20
   deadline when parsed. jb downloads them; this machine gets HTTP 403.
2. PROTOCOL amendment for match-level sources: join ≥ 99% of fixtures on
   (home, away, date); full-time goals agree with vaastav on ≥ 99%.
3. Per past match: remove the margin from the 1X2 and over/under 2.5
   prices, then solve the two Poisson means that reproduce them.
4. Team attack and defence = EWMA of those means before each deadline,
   in a class with the `rates()` signature of `TeamModel`
   (`team_share.py:171`). Only past matches' odds are used, so no odds
   stamp can be after a deadline.
5. Rerun step 1 with these ratings.

**Gate 2:** the same ≥ 1.0 per GW, plus the PROTOCOL §5 adoption rule on
horizons 1 to 3.

**Open problem:** the tool would need a fresh odds file every week. If
that fetch cannot be automated where `fpl update` runs, stop at step 1.

**Size (I):** step 1 about 80 lines; step 2 about 250.

## 7. Phase 6: play against the field

**Gate before building:** the scoreboard's mean edge to the line is
above zero. Below the line, less spread lowers the chance (I, reviewer).

**Maths:** with ownership o and outcome sd σ per player, the variance of
the edge to the field is Σ σ² (x − o)². For a 0/1 pick this is linear:
each picked player costs κ σ² (1 − 2o). A player owned by more than half
the field gets a bonus; a rare one a cost.

**Build:**

1. σ by position and xP band, from training residuals before each
   deadline.
2. o = `selected_by_percent` from the snapshot. The tool stores
   `selected` already; divide by `total_players`.
3. The planner's objective uses xP − κ σ² (1 − 2o) per picked player,
   κ from {0, 0.01, 0.02, 0.05}, tuned leave-one-season-out on the
   share of paths above the line. It is one more linear term.
4. Dial: κ turns negative when the bot is more than one sd of the
   remaining weeks behind the line.

**Gate:** the share of paths above the line rises in the left-out
seasons. Mean points are not the gate.

**Size (I):** about 120 lines.

## 8. Phase 7: injury flags

**Evidence (R):** the fixed rule cut MSE 1.94% on the rule-change
cutoffs. In the season replay the flags model gave +0.52 (SE 0.79) with
a fresh squad and −1.97 (SE 1.63) with one transfer a week. The rule
itself was never replayed.

**Build:** store `chance_of_playing_next_round` and `status` in
`populate.py` next to `news` (`:133`); multiply `xP_gw[h]` by
1 − (1 − chance) × ρ, ρ = 1.0, 0.6, 0.5, before the planner sees it.

**Gate (PROTOCOL.md A9):** the paired difference rule − base is not
negative in realised points and not negative on the yardstick "flags".
The yardstick "base" is reported only: a pick that leaves the best pick
by "base" loses on it by construction. One replay run decides before any
production code.

**Size (I):** about 40 lines.

## 9. Phase 8: forward log

**Why:** replays on 3.5 seasons cannot prove a rank.

**What it follows (D5):** a shadow team on paper, not jb's real team.
The tool carries the shadow team from week to week, so the log is one
season path that the tool alone decided. It needs no login.

**The log:** `<FPL_DATA>/decisions.jsonl`, one line per gameweek, a
`Decision` (pydantic, frozen, in `lazyfpl/domain/shadow.py`): season,
gameweek, deadline, time written, the planner's first `Week` (XI, bench
order, captain, vice, buys, sells, hits, expected points), each squad
player's xP in that gameweek and the price he was bought at, the bank
after the transfers, the free transfers of the next gameweek, and the
points of the manager on the top-1% rank when written.

**`fpl shadow`** (before each deadline):

1. Reads the last `Decision` of the season. None: a new squad from a
   bank of 1000. Otherwise the shadow team: each player sells at the
   game's rule, min(price now, bought + half the rise rounded down).
2. Calls the one use case `usecases.plan()`, as `fpl team` does.
3. Stores the first `Week` as the gameweek's line. A second run before
   the deadline replaces the line, planned again from the gameweek
   before. It refuses when the gameweek's deadline has passed.
4. Prints the plan as `fpl squad` does.

**`fpl log`** (any time): one row per logged gameweek that is finished.
Points by the real rules (auto-subs in bench order, the vice-captain
when the captain did not play, 4 points a hit), the game's
`average_entry_score`, and the gain of the top-1% line over that
gameweek (the line stored with the next gameweek minus this one's).
The line: `leagues-classic/314/standings`, the manager on rank
1% x `total_players` (R).

**Shortcuts, each marked in the code:** no chips (phase 4 adds the
field); a missed gameweek earns no extra free transfer; a shadow player
who has left the game stops the plan.

**Tasks:** T8.1a the domain (`Decision`, sell rule, the step from one
decision to the next, the real scoring); T8.2a the API (two event
fields, `total_players`, the standings call); T8.1b the store, the use
case and `fpl shadow`; T8.2b the scores and `fpl log`.

**Starts:** when phase 3 lands, because before that the tool names no
captain.

**Size (I):** about 250 lines plus tests (the first estimate, 100
lines, was for a log of `fpl team`'s advice, without a team of its
own).

## 10. Order

1. Phase 1, then phase 2. jb reads the scoreboard.
2. Phase 3 (the new planner), then phase 8.
3. Phase 4.
4. Phase 7 (one replay run first).
5. Phase 5 step 1; step 2 only if the odds fetch is solved.
6. Phase 6, only above the line.
