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
- **Full check over every deadline** (`harness/fplcache.py`,
  `results/fplcache_check.json`, R, 2026-12-02).
  - **Source state:** fplcache commit `f1cb4dd`, 8,102 files from
    2021-04-18 to 2026-12-02. `harness/fplcache_manifest.json` names the
    exact file per deadline.
  - **Storage:** 23 MB of snapshots in `.cache/model_eval/fplcache`, plus a
    496 KB shallow clone without file contents, used only for listing.
  - **Timing (A8.4):** every deadline has a snapshot before it.

    | season | deadlines | median age (h) | max age (h) | older than 12 h |
    |---|---|---|---|---|
    | 2021-22 | 38 | 3.6 | 6.0 | 0 |
    | 2022-23 | 38 | 3.6 | 6.2 | 0 |
    | 2023-24 | 38 | 4.7 | 6.2 | 0 |
    | 2024-25 | 38 | 4.5 | 6.0 | 0 |
    | 2025-26 | 38 | 4.3 | 5.6 | 0 |
    | 2026-27 | 13 | 4.5 | 16.8 | 2 |

    - The two old ones are 2026-27 GW10 (12.4 h) and GW13 (16.8 h).
    - Every chosen snapshot has the target GW `is_next`, and the
      previous GW `finished`.
    - No `news_added` is later than the snapshot's path time, so the path
      time reads as UTC.
  - **Join and agreement (A8.2, A8.3).** These exclude GW1, and 2026-27
    GW12-13 (our vaastav copy ends at GW10).
    - Cumulative points match on 100% of rows in 2021-22, 2022-23, 2023-24
      and 2026-27.
    - The misses are 11 of 26,869 in 2024-25 and 37 of 28,960 in 2025-26:
      points corrections (I).
    - Code: 99.96-100%. The misses are 2 ids in 2022-23 and 1 in 2024-25
      (vaastav's end-of-season id map, I).
    - Position and price: 100%.
- **Quirk: the GW1 snapshot is pre-season.** Its cumulative fields hold
  last season's values: `total_points` equals last season's total for
  395/395, 400/400, 406/406, 394/394 and 399/400 nonzero players
  (2022-23 to 2026-27). Do not use cumulative fields at GW1.
- **Coverage:**
  - `ep_next` is set for 99.99-100% of players.
  - `chance_of_playing_next_round` is set for 300-510 players per
    snapshot on average.
  - The archive starts 2021-04-18, so 2020-21 training rows have no
    snapshot.
- **Decision: fplcache is admitted under A8.** It may be used for
  availability features and the `ep_next` benchmark, with the GW1 quirk
  handled.

## 7. Manager rank lines (2026-12-03, phase 1)

- **Source.** `GET {API}/entry/{id}/history/` for 5,000 entry ids drawn
  uniformly from 1 to `total_players` (`pipeline/ranklines.py`; 1 drawn id
  did not exist). Kept: `past` (season, total, rank, rank percentage),
  `current` (per gameweek) and `chips`. No id and no name is stored.
- **Storage.** `.cache/model_eval/managers/history.jsonl`, not in git. A
  rank identifies a manager on the public site, so the file is not
  anonymous.
- **Result** (`pipeline/rankreport.py`, output `results/ranklines.json`).
  A line is the season total at that rank, linear between the two nearest
  sampled managers. In brackets: sampled managers inside the line; for
  rank 10,000 also the two ranks it is read between.

| Season | Sampled | Managers (estimate) | Top 1% line | Top 5% line | Rank 10,000 line | Best in sample |
|---|---|---|---|---|---|---|
| 2021/22 | 1443 | 9.14 M | 2511 (27) | 2352 (148) | 2626 (2; 9546 to 13306) | 2661 |
| 2022/23 | 1817 | 11.41 M | 2521 (41) | 2413 (172) | 2610 (2; 6469 to 22008) | 2623 |
| 2023/24 | 2151 | 10.84 M | 2482 (45) | 2365 (194) | 2574 (3; 8650 to 12128) | 2616 |
| 2024/25 | 2606 | 11.44 M | 2505 (55) | 2400 (239) | 2600 (3; 9553 to 10876) | 2654 |
| 2025/26 | 3268 | 12.99 M | 2316 (48) | 2225 (233) | 2398 (3; 8683 to 10079) | 2449 |

- **Repeat** (R): of the sampled managers in the top 1% of a season, where
  they finished the next season. r is the Pearson correlation of season
  totals over the managers with both seasons (count in brackets).

| Seasons | Top 1%, ranked next | Top 1% again | Top 5% | Top 10% | r |
|---|---|---|---|---|---|
| 2021/22 to 2022/23 | 26 | 8 (31%) | 17 (65%) | 22 (85%) | 0.51 (1321) |
| 2022/23 to 2023/24 | 41 | 13 (32%) | 30 (73%) | 34 (83%) | 0.51 (1670) |
| 2023/24 to 2024/25 | 45 | 8 (18%) | 27 (60%) | 36 (80%) | 0.47 (1980) |
| 2024/25 to 2025/26 | 55 | 7 (13%) | 27 (49%) | 38 (69%) | 0.46 (2400) |
| All four pairs | 167 | 36 (22%) | 101 (60%) | 130 (78%) | |

- **This season after GW13** (descriptive only; 2026-27 is the model
  holdout, so nothing is tuned on it): 56 sampled managers are in the top
  1%. They average 65.7 points a gameweek (854 in total), 0.6 points
  of hits and 127.7 bench points so far. Most common chip weeks:
  3xc: GW3 27, GW7 16; bboost: GW1 27, GW2 8; freehit: GW3 5, GW5 5; wildcard: GW4 19, GW3 9.
- **Checks** (all pass): points never rise with rank in any season; the
  best sampled total is below the winner's (2,799 in 2023/24, 2,810 in
  2024/25); r is 0.46 to 0.51 against the published 0.42.
- **Limits.**
  - **Survivors only.** Every sampled manager has a 2026-27 team. A
    manager who stopped playing is missing, so the repeat shares describe
    managers who kept playing. The share of the sample inside the 1% line
    is 1.9%, 2.3%, 2.1%, 2.1%, 1.5% per season, not 1%.
  - **Manager counts are estimates**: the median of rank × 100 / rank
    percentage over the rows with a percentage of 50 or more. The API rounds the
    percentage, so the count and the 1% rank can be off by about 1%.
  - **Rank 10,000 rests on 2 or 3 sampled managers** per season.
  - **2025/26 is 189 points below 2024/25** at the 1% line. The best
    sampled total falls with it (2,449 against 2,654), so it is in the
    data; it is not checked against a published figure.
  - **The sample cannot be redrawn.** Ids come from the system random
    source: a fixed seed, as PLAN.md section 2 said, would let anyone
    recover each id from the line order.

## 8. Chips per season (2026-12-03, T4.0)

- **Sources.** fplcache `bootstrap-static`: the top-level `chips` list,
  each event's `chip_plays` and `game_settings`. Read: `season_end` of
  2022-23 to 2024-25, `gw01`-`gw19` of 2025-26, every `gwNN` for when
  `chips` appears. Plus premierleague.com pages, quoted below. Scripts were
  throwaway (`/tmp/t40_*.py`, LEDGER row "chips per season").
- **What the snapshots hold** (R):
  - `chips` is absent in every 2022-23 and 2023-24 snapshot and in 2024-25
    `gw01`-`gw15`. It appears from 2024-25 `gw16`; `manager` joins it at
    `gw23`.
  - `chip_plays` counts plays per chip per event. The 2025-26 `gw19`
    snapshot has it for GW1-18; GW19 is not yet played there, so U.
  - `game_settings.max_extra_free_transfers` is 4 in 2024-25 and 2025-26.
    It is absent in 2022-23 and 2023-24.
- **Windows** are the gameweeks a chip can be active. Plays: the sum of
  `chip_plays` over the window; share: plays / `total_players` of that
  snapshot. No play of any chip falls outside the windows below.

| Season | Chip | How many | Window (GW) | Plays (share) | Source |
|---|---|---|---|---|---|
| 2022-23 | wildcard | 2 (R) | 2-16, 18-38 (I) | 4,365,220 (0.381); 4,053,176 (0.354) | [2667053](https://www.premierleague.com/en/news/2667053), chip_plays |
| 2022-23 | freehit | 1 (I) | 2-38 (R) | 5,007,535 (0.437) | 2667053, chip_plays |
| 2022-23 | bboost, 3xc | 1 each (I) | 1-38 (I) | 4,980,135 (0.435); 6,528,401 (0.570) | chip_plays |
| 2023-24 | wildcard | 2 (R) | 2-20, 21-38 (I) | 4,860,956 (0.446); 4,314,679 (0.396) | [3568527](https://www.premierleague.com/en/news/3568527), [3841904](https://www.premierleague.com/en/news/3841904), chip_plays |
| 2023-24 | freehit | 1 (R) | 2-38 (R) | 5,010,775 (0.459) | 3568527, [816951](https://www.premierleague.com/en/news/816951) |
| 2023-24 | bboost, 3xc | 1 each (I) | 1-38 (I) | 4,966,539 (0.455); 6,212,637 (0.570) | chip_plays |
| 2024-25 | wildcard | 2 (R) | 2-19, 20-38 (R) | 5,475,129 (0.476); 4,390,821 (0.382) | `chips` |
| 2024-25 | freehit | 1 (R) | 2-38 (R) | 5,021,006 (0.437) | `chips` |
| 2024-25 | bboost, 3xc | 1 each (R) | 1-38 (R) | 5,016,414 (0.436); 6,733,362 (0.585) | `chips` |
| 2024-25 | manager | 1 (R) | 24-38 (R) | 4,902,508 (0.426) | `chips`, [4230266](https://www.premierleague.com/en/news/4230266) |
| 2025-26 | wildcard, freehit | 2 each (R) | 2-19, 20-38 (R) | GW2-18: 5,726,578 (0.450); 3,767,256 (0.296) | `chips`, [4362027](https://www.premierleague.com/en/news/4362027/whats-new-in-202526-fantasy-two-sets-of-chips) |
| 2025-26 | bboost, 3xc | 2 each (R) | 1-19, 20-38 (R) | GW1-18: 4,498,385 (0.353); 6,120,626 (0.481) | `chips`, 4362027 |

- **How the windows were read.**
  - 2022-23 (2667053, 06 Jul 2022, R): "The Wildcard chip can be used twice
    a season." "The first Wildcard will be available from the start of the
    season until Sat 12 Nov 13:30." "The second Wildcard will be available
    after Mon 26 Dec 13:30 in readiness for the January transfer window
    opening". Free Hit: "(available from Gameweek 2)".
  - 2022-23 World Cup (2667053, R): "Unlimited free transfers can also be
    made between Sat 12 Nov 13:30 and Mon 26 Dec 13:30". The snapshot's
    deadlines are GW16 2022-11-12T11:00Z and GW17 2022-12-26T11:00Z (R; the
    article's 13:30 differs). So GW17 is a free-transfer week without a
    wildcard (I): its `chip_plays` has no `wildcard` entry (R).
  - 2023-24 (3568527, 05 Jul 2023, R): "The first Wildcard will be
    available from the start of the season until the Gameweek 20 deadline
    on Saturday 30 December." 3841904 (28 Dec 2023, R): "The second
    Wildcard of 2023/24 is immediately available for managers to use after
    Saturday 30 December 11:00 GMT". The GW20 deadline is
    2023-12-30T11:00Z (R).
  - Reading a deadline as a window (I): a chip played before the GWn
    deadline is active in GWn. That matches 2025-26, where "this first set
    of chips must be played before the Gameweek 19 deadline" (4362027, R)
    and `stop_event` is 19.
  - Free Hit count 2023-24 (816951, 15 Apr 2024, R): "It can only be used
    once a season." The counts marked I for bboost, 3xc and 2022-23
    freehit are not stated on any page fetched.
- **Free transfers after a wildcard or a free hit.**
  - 2022-23 (2667053, R): "Please note that when playing either a Wildcard
    or your Free Hit chip, any saved free transfers will be lost." "You will
    be back to the usual 1 free transfer the following Gameweek."
  - 2023-24 (3568527, R): the same two sentences, "the usual one free
    transfer". 816951 (R): "Be aware that when playing your Free Hit chip,
    any free transfers carried over from previous Gameweeks will be lost."
  - Banking limit before 2024-25: two (R, 4059225: "This is an increase
    from two.").
  - 2024-25 ([4059225](https://www.premierleague.com/en/news/4059225),
    14 Aug 2024, R): "Firstly, FPL managers will now be able to bank FIVE
    free transfers." "Secondly, you will KEEP your banked transfers even
    when you play a chip." Its example: "four free transfers saved ahead
    of Gameweek 29", a Free Hit in GW29, then "still have four free
    transfers for Gameweek 30".
  - 2025-26: no page dated in that season states the rule (U). The
    2026-27 page [2174900](https://www.premierleague.com/en/news/2174900)
    (20 Jul 2026, R): "When playing either a Wildcard or your Free Hit
    chip, you will KEEP your banked transfers." The snapshot's
    `max_extra_free_transfers` is 4, as in 2024-25 (R). So the 2024-25
    rule held (I).
  - **Answer:** before 2024-25, 1. From 2024-25, the number held in the
    chip week, without the +1 (R, the 4 to 4 example). Fantasy Football
    Scout quotes the FPL rules page (third party, 13 Mar 2025): "If you
    had 2 saved free transfers, you will still have 2 saved free transfers
    the Gameweek after playing the chip." The FPL rules page itself
    (fantasy.premierleague.com/help/rules) is rendered by script and
    returned no text (U).
- **Other chip rules.**
  - **One chip a gameweek.** 2024-25 ([4192707](https://www.premierleague.com/en/news/4192707),
    31 Jan 2025, R): "Remember, you can only play one chip in a Gameweek."
    2026-27 (2174900, R): "Only one chip can be played in a Gameweek."
    2022-23, 2023-24 and 2025-26: no page found (U).
  - **Gameweek 1.** `chip_plays` of GW1 holds only `bboost` and `3xc` in
    all four seasons (R). 2174900 (2026-27, R): the Wildcard "can't be
    cancelled once played or played in Gameweek 1"; "The Free Hit can't be
    played in Gameweek 1."
  - **Free Hit in consecutive gameweeks** (2025-26, 4362027, R): "you
    cannot play this chip in both Gameweek 19 and Gameweek 20." Before
    2025-26 there was one Free Hit, so the case does not arise.
  - **Free Hit squad** (816951, R): "their 15-man line-up is returned to
    how it was at the start of the Gameweek for the next deadline."
  - **AFCON top-up 2025-26** ([4373187](https://www.premierleague.com/en/news/4373187/whats-new-for-202526-changes-in-fantasy-premier-league),
    10 Aug 2025, R): "Their total number of free transfers in Fantasy will
    be topped up to the maximum possible number of five in Gameweek 16".
  - **Assistant manager, 2024-25 only** (not modelled). `chips`: id 6,
    GW24-38, adds a 16th squad slot for one of 20 `MNG` elements (R).
    4230266 (27 Jan 2025, R): "your chosen Assistant Manager will join
    your team for three consecutive Gameweeks." "During the time when the
    Assistant Manager chip is active, you will NOT be able to use any other
    chip." `chip_plays` `manager` per GW24-38 (R): 1,177,726; 901,391;
    390,248; 352,459; 293,173; 105,465; 276,833; 275,454; 286,588;
    195,973; 111,707; 197,884; 188,132; 76,895; 72,580. These count
    activations, not active weeks (I: GW25 is below GW24). 4362027 (R):
    "There will be no Assistant Manager chip in Fantasy this season."
- **Quirks.**
  - 2022-23 GW7 has empty `chip_plays` (R); reason U.
  - 2025-26 `gw01`-`gw13`: the second `freehit` (id 6) carries
    `overrides.rules.squad_squadsize: 16`; from `gw14` it is `{}` (R).
    Do not read chip rules from `overrides`.
  - 2025-26 GW19 deadline: snapshot 2025-12-30T18:00Z, articles "18:30 GMT"
    (R both).
