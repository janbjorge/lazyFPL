# Data (2026-12-01)

Tags as in README.md.

## 1. Sources

- **vaastav/Fantasy-Premier-League**
  ([repo](https://github.com/vaastav/Fantasy-Premier-League), R). Four
  files per season under `data/<season>/`: `gws/merged_gw.csv`,
  `players_raw.csv`, `teams.csv` and `fixtures.csv`.
  `harness/fetch.sh` downloads them for 2020-21 to 2026-27 into
  `.cache/model_eval/vaastav/`.
  - All 28 files answered HTTP 200 on 2026-12-01.
  - 2026-27 `merged_gw` covers GW1-10, while the live season was at
    GW13.
- **FPL API, as lazyfpl uses it.** `bootstrap-static` and
  `element-summary/{id}`. lazyfpl keeps only `fixtures` from the
  latter and drops its `history` (`lazyfpl/adapters/fpl_api.py:35`,
  R). So the current season's form comes only from vaastav, which lags
  behind.

## 2. Columns in `merged_gw.csv` (`scratch/inspect_vaastav.py`, R)

| from | columns |
|---|---|
| every season | total_points, minutes, goals_scored, assists, clean_sheets, goals_conceded, own_goals, penalties_saved/missed, yellow/red_cards, saves, bonus, bps, influence, creativity, threat, ict_index, team_h_score, team_a_score, value, selected, transfers_in/out/balance, was_home, opponent_team, fixture, kickoff_time, position, xP |
| 2022-23 | expected_goals, expected_assists, expected_goal_involvements, expected_goals_conceded, starts |
| 2024-25 only | mng_* (assistant-manager chip) |
| 2025-26 | defensive_contribution, tackles, recoveries, clearances_blocks_interceptions |

Rows per season, before any filtering:

| season | 2020-21 | 2021-22 | 2022-23 | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
|---|---|---|---|---|---|---|---|
| rows | 24365 | 25447 | 26505 | 29725 | 27605 | 29757 | 6562 |

## 3. Joins

- **Player.** `element` is a per-season id. Map it to `code` through
  that season's `players_raw.csv`. `code` is the stable person key:
  this was measured in the stable-id work and is used by lazyfpl since
  commit 949d63b (U here: not re-run in this note).
- **Team.** `teams.csv` maps the season's team id to a stable team
  `code`.
- **Fixture.** A row's `fixture` id plus `was_home` gives its team and
  opponent through `fixtures.csv`. The harness uses this, not team names.

## 4. Leaks and quirks

- **The `xP` column leaks the result**
  (`scratch/inspect_vaastav.py`, `scratch/xp_leak.py`, R).
  - Played rows, 2022-23 to 2024-25: players who then scored ≥ 10 points
    had 2.6 to 3.8 more xP than players who scored ≤ 2 with the same
    4-match form.
  - Its correlation with that match's points is 0.46-0.53, against
    0.18-0.21 for 4-match form.
  - From 2025-26 its scale changed: played rows average 0.55 xP against
    2.99 points.
  - So it is not a benchmark.
- **`teams.csv` is an end-of-season snapshot** (R).
  - 2024-25 `position` is the final table (ARS 2, AVL 6).
  - 2023-24 `position` is 0.
  - 2026-27 `strength` is blank. `HistoricTeam.strength: int` in
    `populate.py` will probably reject that (I, not run).
  - So `strength` is banned as a feature (PROTOCOL.md §3).
- **`players_raw.csv` is an end-of-season snapshot.**
  `chance_of_playing_*`, `news` and `ep_next` have no per-GW history
  (R, header read).
- **Assistant managers.** 2024-25 has `AM` rows; the harness drops them
  (R).
- **Two-fixture player-gameweeks:** 1437 in 2020-21, 983 in 2023-24 and
  374 in 2024-25 (R).
- **Scoring changed in 2025-26.** Defensive-contribution points are new,
  so `total_points` is not comparable across the boundary (R: the
  columns appear in 2025-26; PRIOR-ART.md §7, LiveFPL).

## 5. lazyfpl's own data path (for Phase 4)

- **Survivorship:** only live codes are kept
  (`lazyfpl/application/populate.py:117-123`, R).
- **Missing current-season history:** `element-summary` `history` is
  dropped (§1).
- **The stored `Game`** keeps only points, minutes, venue, opponent and
  position (`lazyfpl/domain/models.py:41`, R).

## 6. fplcache (candidate under PROTOCOL A8)

[Randdalf/fplcache](https://github.com/Randdalf/fplcache) archives FPL
`bootstrap-static` about 4 times a day since 2021. The layout is
`cache/{year}/{month}/{day}/{HHMM}.json.xz`, without zero padding
(R, repo page, 2026-12-02).

- **Need (A8.1).** It has `ep_next`, `chance_of_playing_*`, `news` and
  `status` as of each deadline:
  - for availability (README, Open leads);
  - for the benchmark against FPL's own xP.
  vaastav's `players_raw.csv` is an end-of-season snapshot (§4). Its
  git history is reported to be about 45 h old at the median deadline
  (U, a third-party PR).
- **Pilot on one snapshot** (`scratch/fplcache_pilot.py`, R): 2024-25 GW10,
  file `2024/11/2/0630.json.xz`, 108 KB. That is 4.5 h before the GW10
  deadline of 11:00 UTC; GW9 was `finished` and `data_checked`.
  - **Join (A8.2):** all 670 elements match vaastav `players_raw` by id,
    with identical `code` (670/670).
  - **Agreement (A8.3):**
    - `element_type`: 670/670.
    - `now_cost` against merged_gw GW10 `value`: 670/670.
    - Cumulative `total_points` against merged_gw GW1-9: 670/670.
    - Team id: 660/670. Expected (I): `players_raw` holds each player's
      end-of-season team, so mid-season moves differ.
    - `selected_by_percent` against merged_gw `selected` /
      `total_players`: corr 0.9998, max difference 1.25 percentage
      points (transfers between snapshot and deadline, I).
  - **Fields:**
    - `chance_of_playing_next_round` set for 368 of 670.
    - Status: a 452, d 42, i 60, s 2, u 112, n 2.
    - Latest `news_added`: 2024-11-01 17:00 UTC.
  - **Not yet checked (A8.4):** gaps and snapshot age over every deadline.
- **Fetch plan.** Only the last snapshot before each deadline: about 190
  files for 5 seasons, about 20 MB. No full clone (about 767 MB).
