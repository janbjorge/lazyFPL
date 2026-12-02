# Pre-protocol evidence (2026-12-01)

These are the scratch measurements made before PROTOCOL.md existed. The
scripts are in `scratch/`. They read `~/.cache/lazyfpl/games.json`,
which every `fpl update` rewrites, so reruns will not match exactly.
Tags as in README.md; R here means measured by the named script on
2026-12-01.

## 0. Defects that apply to every number below

- **Survivorship.** `populate` keeps only players whose code is in the
  live bootstrap (`lazyfpl/application/populate.py:117-123`, R). So the
  2024-25 pool holds only players still in FPL in Dec 2026.
- **The eval needs the future.** Players without 3 future rows are dropped
  (for example `scratch/eval_loss.py`, `len(gs) - i0 < LOOKAHEAD`, R).
- **Leaky team strength.** The `opponent_strength` / `team_strength`
  features come from `teams.csv`, an end-of-season snapshot (DATA.md
  §4, R).
- **Narrow scope.** One season (2024-25), cutoffs GW8-35. Next-3-fixture
  sums, not gameweeks. Pools differ slightly between scripts (3514 to
  3600 player-cutoffs).

## 1. Current model vs baselines (`scratch/eval.py`, `scratch/analyze.py`, R)

28 cutoffs, 3514 player-cutoffs, regulars (mean minutes ≥ 60 over the
last 3). Mean actual 3-fixture points: 8.87.

| model | RMSE1 | RMSE3 | bias3 | Spearman3 | pts/pick | capture |
|---|---|---|---|---|---|---|
| current per-player MLP | 4.08 | 7.93 | -1.01 | 0.179 | 10.77 | 12.5% |
| last-3 mean | 3.57 | 8.02 | +1.41 | 0.220 | 10.86 | 13.4% |
| last-10 mean | 3.26 | 6.52 | +0.40 | 0.322 | 11.44 | 18.9% |
| pooled ridge, MSE | 3.10 | 5.87 | +0.30 | 0.397 | 12.10 | 25.2% |
| pooled, Huber | 3.21 | 6.27 | -2.12 | 0.391 | 12.02 | 24.4% |
| pooled, MAE | 3.33 | 6.79 | -3.14 | 0.352 | 12.00 | 24.2% |
| pooled, Poisson | 3.10 | 5.88 | +0.31 | 0.396 | 12.07 | 24.8% |

- **Pooled ridge vs MLP, paired:** ΔMSE3 -28.48 (cluster SE 1.16),
  ΔSpearman +0.217 (SE 0.019), Δpts/pick +1.33 (SE 0.36).
- **The MLP predicts noise.** Its prediction sd is 2.76, against 0.91 for
  the ridge and 3.22 for the actual points.
- **`fpl update` reports a misleading accuracy.** Its backeval is
  in-sample, scored on the last 10 games, which training upsampled up to
  16x. It shows RMSE 1.10, while the real next-fixture RMSE is 4.08.
- **The MLP's input.** It never sees the predicted fixture's own opponent
  or venue (`lazyfpl/domain/prediction.py` `samples`,
  `expected_points`, R).

## 2. Calibration, next fixture (`scratch/calibration.py`, R)

| xP decile | MLP xP → actual | ridge xP → actual |
|---|---|---|
| 1 | -0.89 → 3.03 | 1.51 → 1.79 |
| 5 | 1.82 → 2.93 | 2.94 → 2.95 |
| 9 | 5.36 → 3.24 | 3.99 → 3.72 |
| 10 | 8.59 → 3.68 | 4.71 → 4.71 |
| top-1 per GW | 13.44 → 5.11 | 5.58 → 4.79 (SE 0.90) |

## 3. Form decay (`scratch/eval_recency.py`, `scratch/eval_recency_paired.py`, R)

A game k games back gets weight 0.5^(k/h).

- **Best half-lives:** 12 games for points and 1 game for minutes. That
  scores RMSE3 5.834, Spearman 0.410, capture 25.8%.
- **Weight shares.** At h = 12, the last 3 games carry 0.159 of the
  weight and the last 12 carry 0.500; a game 38 back still weighs 0.111.
  At h = 1 for minutes, the last game carries 0.500 and the last 3 carry
  0.875.

| comparison | ΔMSE3 (SE) | ΔSpearman (SE) | Δpts/pick (SE) |
|---|---|---|---|
| best vs career means | -1.65 (0.20) | +0.068 (0.007) | +0.44 (0.31) |
| hot form (points h = 3) vs best | +0.86 (0.15) | -0.024 (0.005) | -0.40 (0.28) |
| minutes h = 1 vs career minutes | -0.42 (0.22) | +0.022 (0.007) | +0.20 (0.26) |
| training rows weighted, half-life 365 d | +0.09 (0.06) | -0.002 (0.002) | +0.18 (0.12) |
| … 180 d | +0.21 (0.09) | -0.004 (0.003) | +0.28 (0.17) |
| … 90 d | +0.38 (0.13) | -0.008 (0.003) | +0.33 (0.21) |

## 4. Losses and learners (`scratch/eval_loss.py`, R)

- **Baseline:** MSE ridge with the §3 features. RMSE3 5.839, Pearson
  0.395, Spearman 0.405, capture 26.4%.
- **Deltas against it:**

| variant | ΔMSE3 (SE) | ΔSpearman (SE) | Δpts/pick (SE) |
|---|---|---|---|
| hurdle P(0 / sub / 60+) × pts given class | +0.02 (0.06) | +0.001 (0.002) | -0.06 (0.18) |
| categorical cross-entropy over points | +0.46 (0.08) | -0.002 (0.002) | -0.16 (0.20) |
| MSE + ListNet, λ = 1 and 10 | -0.00 (0.01 / 0.03) | 0.000 | +0.01 / +0.00 |
| pooled MLP, 32 hidden, 3 seeds | +0.77 (0.36) | -0.027 (0.009) | +0.22 (0.26) |
| + log ownership | -0.10 (0.06) | +0.003 (0.002) | +0.18 (0.16) |

**Why the loss matters little (I).** The optimizer sums xP, so the
target is the conditional mean. Losses whose minimiser is the mean (MSE,
Poisson, cross-entropy then the expected value) aim at the same thing;
MAE and Huber aim lower.

## 5. Noise ceiling (`scratch/eval_loss.py`, R)

Split-half reliability of season regulars' per-game points: odd games
against even games. Per-game ρ1 = r / (n − (n−1)r); 3-fixture
ρ3 = 3ρ1 / (1 + 2ρ1); the maximum Pearson is about √ρ3.

| season | regulars | split-half r | ρ1 | ρ3 | max Pearson, 3 fixtures |
|---|---|---|---|---|---|
| 2022-23 | 76 | 0.692 | 0.107 | 0.263 | 0.513 |
| 2023-24 | 79 | 0.723 | 0.121 | 0.292 | 0.541 |
| 2024-25 | 100 | 0.540 | 0.058 | 0.157 | 0.396 |

**Caveat (I).** The ceiling treats fixture effects and changes within a
season as noise, so the true ceiling is higher. Its pool also differs
from the eval pool.

## 6. Team context and lineups

- **Team and opponent point totals plus core-player minutes**
  (`scratch/eval_context.py`, R): ΔMSE3 +0.19 (SE 0.09), ΔSpearman
  -0.004 (SE 0.002), Δpts/pick +0.15 (SE 0.22).
- **Pairwise plus-minus** (`scratch/eval_lineup.py`, R): one
  coefficient per teammate and per opponent, by defender/attacker group.
  It was worse at every λ in {3, 10, 30, 100}, even with the real
  lineups.
  - Best, λ = 100: ΔMSE3 +0.69 (SE 0.32), ΔSpearman -0.021 (SE 0.009),
    Δpts/pick -0.73 (SE 0.28).
  - With the real lineups: +0.82 (SE 0.32).
- **Correlation of residual points in the same match**
  (`scratch/synergy.py`, R). Residual = points minus the season mean;
  both players 60+ minutes.
  - Same team: GKP-DEF +0.569, DEF-DEF +0.546, DEF-MID +0.140, MID-FWD
    +0.126, MID-MID +0.108, DEF-FWD +0.039.
  - Against the opposing defence: FWD-GKP -0.328, FWD-DEF -0.308, MID-DEF
    -0.236.
  - A same-team MID+FWD pair has a pair-sum sd of 5.27, vs 4.97 if
    independent.
- **What correlation changes (I).** It changes risk, not expected squad
  points, because expectations add up.

## 7. Season-level levers (`scratch/levers.py`, R)

- **Luck.** One player-game has sd 3.22. An XI plus captain has a season
  luck sd of 74 points, assuming independence.
- **The edge needed for 2 luck-sd over a season:** 0.326 points per
  player-game, which is 10.1% of one game's sd.
- **Ridge vs MLP:** +0.443 per player-game = 202 points per season =
  2.7 luck-sd. This assumes free reselection.
- **Ridge per-game signal:** Pearson 0.269, which explains 7.2% of one
  game's variance.
- **Captaincy.** Within the model's top 11, the hindsight-best captain is
  worth +9.24 per GW (351 per season). The models' top pick vs a random
  XI captain:
  - ridge: -0.01 (SE 0.82);
  - MLP: +1.27 (SE 0.70).
  The answer is unclear with 28 GWs.
- **Doubles and blanks.** 2023-24: 23 team-doubles in 6 GWs and 23
  team-blanks in 6 GWs. 2024-25: 10 team-doubles in 4 GWs and 10
  team-blanks in 3 GWs.
- **Horizon.** xP sums the next 3 fixtures, not gameweeks
  (`lazyfpl/domain/prediction.py` `expected_points`, R).
