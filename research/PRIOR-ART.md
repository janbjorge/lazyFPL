# Prior art (fetched 2026-12-01)

Tags as in README.md. R = the linked page was fetched on 2026-12-01 and
read (often only the abstract or the method section; each entry says
which).

## 1. OpenFPL: Groos 2025 ([arXiv 2508.09992](https://arxiv.org/abs/2508.09992), [code](https://github.com/daniegr/OpenFPL); R, HTML full text)

- **Model:** per-position pooled ensembles of random forest and XGBoost:
  GK, DEF, MID, FWD and AM. Each forecast is the median of 50 models.
- **Data:** vaastav FPL plus Understat, 2020-21 to 2023-24. Missing
  2020-21 Understat values are imputed by 1-NN.
- **Features:** about 200 rolling means over 1, 3, 5, 10 and 38 matches:
  - player: points, minutes, ICT, BPS, goals, assists, xG, xA, xGChain,
    xGBuildup, shots, key passes;
  - team and opponent: goals, xG, xGA, PPDA, deep;
  - FPL availability %.
  It uses no betting odds and no expected-minutes model.
- **Target and objective:** next-match points, min-max scaled.
  Hyperparameters are searched on RMSE. Sample weights are balanced across
  return categories.
- **Test:** prospective, 2024-25 GW32-38, against FPL Review (paid). The
  return categories (§2.5 of the paper):
  - Zeros: did not play;
  - Blanks: played, ≤ 2 points;
  - Tickers: 3-4 points;
  - Haulers: ≥ 5 points.
- **1-GW RMSE by category:**

  | | Zeros | Blanks | Tickers | Haulers |
  |---|---|---|---|---|
  | FPL Review | 0.689 | 1.189 | 1.594 | 5.172 |
  | OpenFPL | 0.818 | 1.291 | 1.517 | 5.142 |
  | Last-5 mean | 0.791 | 1.400 | 2.136 | 5.613 |

  OpenFPL wins on Tickers and Haulers. It loses on Zeros and Blanks,
  which the paper attributes to having no minutes model.
- **Limits:** one benchmark and 7 gameweeks.

## 2. AIrsenal: Alan Turing Institute ([blog](https://www.turing.ac.uk/news/airsenal), 2019, R; [repo](https://github.com/alan-turing-institute/AIrsenal), NOTES.md returned 404)

- **Team model:** Bayesian Dixon-Coles. Each team has attack α and
  defence β, plus home advantage γ (about 1.3). It gives a probability
  for every scoreline.
- **Player model:** a multinomial for each team goal: score, assist or
  no involvement. The player's simplex θ is scaled by minutes:
  Pr(score) = Tθ₀/90. Priors are empirical Bayes by position.
- **Expected points:**
  E[pts] = ∫dT Σ_N Σ_m points(m) Pr(m | T, N) Pr(N) p(T).
  Defensive points come from the team model.
- **Minutes:** the last-3 average for DEF and GK; a Monte Carlo over
  recent minutes for attackers. Injuries are not modelled.
- **Accuracy:** no figures published.

## 3. Plus-minus in soccer (R, abstracts only)

- **[Kharrat 2017](https://arxiv.org/abs/1706.04943):** plus-minus
  ratings with goal, xG and expected-points variants.
- **[Matano 2018](https://arxiv.org/abs/1810.08032):** soccer has "low
  scoring with a low number of substitutions". A Bayesian adjusted
  plus-minus (APM) with a FIFA-rating prior "predicts better than both
  standard APM and a model using only FIFA ratings". No magnitude given.
- **[Bajons 2024](https://arxiv.org/abs/2407.17832):** regularised APM on
  possession sequences.
- **What we take (I):** pairwise player effects need strong priors or
  richer events than FPL rows. This agrees with EVIDENCE.md §6.

## 4. Player chemistry: Bransen & Van Haaren 2020 ([arXiv 2003.01712](https://arxiv.org/abs/2003.01712); R, abstract)

Offensive and defensive chemistry for pairs of players, built from match
event data over 361 seasons. FPL data has no events, so it doesn't apply
directly (I).

## 5. Manager skill: O'Brien, Gleeson & O'Sullivan 2020 ([arXiv 2009.01206](https://arxiv.org/abs/2009.01206); R, HTML incl. supplement)

- **Skill persists.** Season points correlate r = 0.42 between 2018-19
  and 2017-18 (n = 2,577,419). Adjacent seasons range 0.37-0.47.
- **Drivers of success:** long-term planning, plus:
  - team value: +21.8 points per extra £1M at GW19;
  - chip timing: 79.4% of the top 10k used Bench Boost in DGW35, vs
    28.9% of the rest.
- **Points per season by tier:** top 1,000: 2,489.82; top 1M: 2,150.11.

## 6. Human and market signals: Bonello 2019 ([arXiv 1912.07441](https://arxiv.org/abs/1912.07441); R, abstract)

Betting markets, expert and public opinion, and fixture difficulty were
added to statistical predictors. That gave +300 points in 2018/19 (about
11 per week) and a top-0.5% rank. Which signal mattered most was not read
(the PDF text was not extractable).

## 7. Other systems and claims

- **[LiveFPL expected points](https://www.livefpl.com/expected-points)**
  (R, page):
  - **Minutes model first:** start probability and P(subbed before 60).
  - **Per-90 rates:** from xG, xA and events, with last season as a
    prior.
  - **Team side:** a Poisson team model gives clean sheets and goals
    conceded.
  - **Defensive contributions:** thresholds of 10 actions for DEF, and
    12 including recoveries for MID/FWD.
  - **Noise floor:** "even a perfect model has an error of about 2.8
    points RMSE per player per gameweek", with no derivation given (so
    the figure is U).
- **[Ramezani 2025](https://arxiv.org/abs/2505.02170)** (R, abstract):
  a joint MILP squad selection scored 743/741 points against 643 for a
  two-stage heuristic (2023/24, GWs 1-26).
- **[Gupta 2019](https://arxiv.org/abs/1909.12938)** (R, abstract): ARIMA
  plus RNN, with an LP for the team. No numbers in the abstract.
- **Matthews, Ramchurn & Chalkiadakis**, AAAI 2012
  ([page](https://ojs.aaai.org/index.php/AAAI/article/view/8259); U, from
  a search summary): Bayesian reinforcement learning team formation, about
  the top percentile of 2.5M managers.
- **Reported RMSEs** (U, search snippets): 2.0-2.2 per player-GW in
  student papers; bawler.ai's walk-forward "average miss" 2.35 (probably
  MAE); fergies-regression, where minutes_roll3 is ~66% of feature
  importance. The populations differ, so these are not comparable.

## 8. Code-level details (research agent, 2026-12-01)

A subagent read these at the source on 2026-12-01. They are reported here
without the orchestrator re-reading them; the agent's tags are kept.

- **OpenFPL code** ([repo](https://github.com/daniegr/OpenFPL)). The
  repo publishes no per-player predictions for 2024-25 GW32-38:
  `data/predictions.csv` has only 5 sample rows from GW38. So no exact
  head-to-head is possible.
  - Features are per-match means, not per-90.
  - Missing history becomes 0 (`np.nan_to_num` in `play.ipynb`).
  - Cross-validation splits by team, in 5 folds.
- **AIrsenal code** ([repo](https://github.com/alan-turing-institute/AIrsenal),
  `src/airsenal/`, `main`).
  - **Team model** (`prediction/team_models/xg.py`): λ = venue mean ×
    attack × defence, with prior_matches = 5 and a decay of 0.6 per
    year. Promoted teams start at 1.0. Scorelines are treated as
    independent Poisson or Conway-Maxwell (`scorelines.py`).
  - **Player shares** (`player_models/xg.py`, `conjugate.py`,
    `scaling.py`): score and assist counts come from finishing × xG and
    creation × xA. The prior is the position's pooled counts, with
    strength {GK 700, DEF 15, MID 6, FWD 60}. Time decay is 0.2 per year.
    The shares are scaled by minutes/90.
  - **Points components** (`point_components/`):
    - attacking: a multinomial over the team's goal count;
    - clean sheet: P(concede 0), only if minutes ≥ 60;
    - goals conceded: GK and DEF lose (n//2)·minutes/90;
    - bonus, saves and defensive contributions: empirical-Bayes means
      with n_prior = 10, bucketed by minutes 60-90 and 30-59.
  - **Minutes** (`minutes_models/recent.py`): uniform over the last 3
    minute values. A player flagged ≤ 50% gets 0.
- **FPL scoring, 2026-27.** From the live API `game_config.scoring`:
  - goal: GKP 10, DEF 6, MID 5, FWD 4;
  - clean sheet: 4 / 4 / 1 / 0;
  - goals conceded: -1 for GKP and DEF;
  - defensive contribution: 2 for DEF, MID and FWD;
  - the same for all: assist 3, appearance 1 (short) or 2 (long), save 1,
    penalty save 5, penalty miss -2, yellow -1, red -3, own goal -2.
  - **Thresholds** ([PL news, 2025-08-10](https://www.premierleague.com/en/news/4373187/whats-new-for-202526-changes-in-fantasy-premier-league)):
    10 CBIT for DEF and 12 CBIRT (recoveries included) for MID/FWD,
    capped at 2 points per match.
  - **Not seen at an official source (U):** per-3-saves, per-2-conceded
    and the 60-minute line. 2025-26 non-DC values are assumed unchanged.
- **Minutes models.**
  - [tonyjward/fpl-starts](https://github.com/tonyjward/fpl-starts):
    logistic P(start) with 6 inputs. Brier is 24.6% better than "started
    last GW".
  - [FPL-Lab PR #23](https://github.com/AFG-design/FPL-Lab/pull/23):
    XGBoost for P(start), minutes if starting, P(bench appearance) and
    minutes from the bench. On 2024-25: start Brier 0.184→0.149, 60+
    Brier 0.187→0.163, minutes RMSE 31.4→29.6.

## 9. What the protocol takes from this (I)

- One pooled model per position, not one per player (§1, EVIDENCE.md §1).
- Underlying stats and team/opponent xG as features (§1, §7): ladder R3.
- A minutes model (§1 limits, §7): ladder R2.
- Team-then-share for "who with, who against" (§2), instead of pairwise
  effects (§3): ladder R4.
- An RMSE/MSE objective (§1), as EVIDENCE.md §4 also found.

## 10. Re-survey for new ideas (two research agents, 2026-12-02)

Two subagents searched and read these on 2026-12-02. They are reported here
without the orchestrator re-reading them. R and S are the agents' tags:
R = the agent fetched and read the page, S = search snippet only.

- **Forecasts are at the noise ceiling.** FPL Review reports RMSE 2.803
  against 2.806 for a simulated perfect model (2022/23 GW1-21, N = 3,730;
  [R](https://docs.fplreview.com/articles/ultimate-truth/), self-published).
- **Distribution output.** A two-component Poisson mixture transformer
  ([ICAART 2026, R](https://www.scitepress.org/Papers/2026/143580/143580.pdf)):
  test MSE 9.31 against 9.89 for the same network with a point output and
  10.51 for a 5-game mean. MSE only; no calibration or log-likelihood.
- **Season replays in points are noisy everywhere.**
  - [bendrouet/fpl-mdp](https://github.com/bendrouet/fpl-mdp) (R):
    2021-22 to 2025-26, no chips. +161 against the average manager
    (SE 35). Horizons 3 and 5 beat horizon 1 by +97 (SE 56) and
    +106 (SE 48). A banked free transfer is worth 1.7 to 2.7 points.
  - [AkshitPareek PR 20](https://github.com/AkshitPareek/fpl-lineup-optimizer/pull/20)
    (R): an ML blend cut MAE from 1.29 to 1.19, but the replay moved
    −0.76 ± 2.42 points per week over 102 weeks.
  - [Uppsala 2025](https://uu.diva-portal.org/smash/get/diva2:1972615/FULLTEXT02.pdf)
    (R): XGBoost had the lower error but fewer points than a linear
    model (1,256 against 1,293, GW1-21 of 2024/25).
  - [ISE3230](https://github.com/whwlgkqjxm/ISE3230-Group5-FPL) (R):
    a horizon-3 MILP scored 1,968 against 2,000 for a most-owned squad
    (2025-26, one season, ownership source not stated).
- **Solver practice.**
  - [Open FPL solver](https://raw.githubusercontent.com/solioanalytics/open-fpl-solver/main/data/comprehensive_settings.json)
    (R): horizon 8, decay 0.9, free-transfer value 1.5.
  - [FPL Review](https://docs.fplreview.com/the-model/solvers/settings/)
    (R): depth 6, decay 0.85, free-transfer value 1.75.
  - Both re-solve with noise on the forecasts and keep the most frequent
    move ([R](https://docs.fplreview.com/the-model/solvers/sensitivity-analysis/)).
    Neither reports a measured gain in points.
- **Market odds.** At match level the closing line beat Dixon-Coles and
  Elo in 14 of 14 seasons (RPS 0.1937 against 0.1999 and 0.2002;
  [R](https://github.com/danny23delee/pl_model)). football-data.co.uk
  has free pre-closing 1X2 odds, collected Friday and Tuesday afternoons
  (S). No free archive of goalscorer odds or predicted line-ups was
  found.
- **Rank and opponents.** Haugh & Singal
  ([R](http://www.columbia.edu/~mh2078/DFS_Revision_1_May2019.pdf)):
  mean-variance against a stochastic benchmark with Dirichlet-multinomial
  opponents; it won top-heavy daily contests and lost the others over
  17 weeks. For a fixed expected gain, ownership is a constant
  ([AlpsCode, R](https://alpscode.com/blog/optimal-in-fpl/)). No FPL
  rank study with results was found.
- **Crowds.** Goldstein, McAfee & Suri
  ([EC 2014, R](https://mc4f.ee/Papers/PDF/Smartcrowds.pdf)): the
  plurality captain of the top managers scored above 300 points a season
  (2012/13); a random manager 212. Past-season picks of managers are not
  kept by the API (S).
- **News text.** Tamimi & Tran
  ([2025, R](https://reference-global.com/download/article/10.2478/ijcss-2025-0008.pdf)):
  "played last match" (86.22% accuracy) beat every participation model,
  and news did not help boosted trees (MSE 7.27 without, 7.51 with).
- **Elite managers.** Bench Boost 23.2 points for the top 10k against
  13.8 for the rest (O'Brien, [R](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0246698)).
- **Nothing found** (one search each, so absence is not confirmed):
  decision-focused learning, tree search or chip-timing optimisation for
  FPL, or a quantile or conformal forecast paper.

What we take (I): no published method beats the frozen model's kind of
forecast by a margin that survives a season replay. The open ground is
the decision layer and how it is measured (LEDGER.md, "explore: season
simulator").
