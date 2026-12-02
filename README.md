<p align="center">
  <a href="https://pypi.python.org/pypi/lazyfpl"><img src="https://github.com/janbjorge/lazyFPL/blob/main/logo.png?raw=true" alt="lazyFPL"></a>
</p>

<p align="center">
    <em>Fantasy Premier League Team Optimizer - Win at FPL with Laziness</em>
</p>

<p align="center">
<a href="https://github.com/astral-sh/ruff" target="_blank">
    <img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Package version">
</a>
<a href="https://pypi.python.org/pypi/lazyfpl" target="_blank">
    <img src="https://img.shields.io/pypi/v/lazyfpl.svg" alt="Package version">
</a>
<a href="https://pypi.python.org/pypi/lazyfpl" target="_blank">
    <img src="https://img.shields.io/pypi/pyversions/lazyfpl.svg" alt="Package version">
</a>
<a href="https://pypi.python.org/pypi/lazyfpl" target="_blank">
    <img src="https://img.shields.io/pypi/l/lazyfpl.svg" alt="Supported Python versions">
</a>
</p>

#
The _Fantasy Premier League Team Optimizer_ employs data-driven methods for analyzing and optimizing Fantasy Premier League (FPL) team selections. It is an essential tool for FPL players who wish to leverage statistical models and optimization algorithms for a competitive advantage.

## Why Model Training is Essential
In this application, training a machine learning model is critical as it allows for nuanced understanding and prediction of FPL player performances. By analyzing historical data, the model identifies patterns and trends, offering forecasts about future player performances. These predictions are invaluable for strategic team selection and transfer decisions, providing users with a significant edge in the game.

# Architecture
The code follows clean architecture: dependencies point inward only, and `tests/test_architecture.py` enforces it.

- `lazyfpl/domain`: entities (`Game`, `Player`, `Squad`) and pure logic: scoring, as-of features (`history`, `features`, `team_share`) and xP (`prediction`), squad search (`optimizer`) and transfer search (`transfer`). No I/O.
- `lazyfpl/application`: the use cases (`usecases`, `populate`) and the ports they need (`ports`): `Repository`, `FplSource` and `Regressor`.
- `lazyfpl/adapters`: the port implementations. `files` stores data, `fpl_api` talks to the FPL API and vaastav's history, `ridge_regressor` is the ML backend, `console` renders text.
- `lazyfpl/cli.py`: the composition root. It wires adapters into use cases.

## ML backend
One ridge regression, in numpy, is pooled over every player-fixture since 2020-21, including players who have left. Its features are as of each kickoff: points and minutes form, team attack and defence ratings, a minutes model, and a team-then-share expected-points estimate (team Poisson rates, the player's share of his team's goals and assists, the FPL scoring table). A player's xP is the sum of its predictions over the next `FPL_LOOKAHEAD` gameweeks whose deadline has not passed: a double gameweek counts both fixtures, a blank counts 0.

The model is trained only on players who appeared in at least one of their team's last 5 matches. A player outside that group, for example one back from a long injury or a player whose last appearances were at the end of last season, gets the team-then-share estimate instead, never below 0. `fpl players` marks such players with `*` in the `Est` column. News, injuries and suspensions are not in the model: use `--no-news` to leave out players with news attached.

## Storage
`fpl update` writes a snapshot to `FPL_DATA` (default `~/.cache/lazyfpl`): `games.json` plus the trained model in `model`. It replaces the snapshot, retrains the model and swaps the new one in (a failed run keeps the old one), then prints a walk-forward check over the last 5 finished gameweeks against the mean of each player's last 10 games. Data from older versions (`.database.sqlite3`) is not read; run `fpl update` once.

## Command Line Interface (CLI) Usage
```bash
# Fetch the latest data, retrain the model and print its accuracy.
# Run it once per gameweek.
fpl update

# Players by expected points (xP): top 5 per position, without news.
fpl players --top 5 --no-news

# Differentials: players few managers own, ranked by xP per owner.
fpl players --differential --top 3

# The 3 best squads within 100.0m that include Haaland and leave out Arsenal.
fpl squad --budget 1000 --include Haaland --exclude Arsenal

# Your current team, plus the best transfers of up to 2 players.
fpl team --transfers 2 --add Salah --exclude Alexander-Arnold
```

On `fpl squad` and `fpl team`, `--include` and `--add` take a webname or full name that matches one player, and `--exclude` a webname or team name. A name that matches nothing, or an ambiguous one, is an error.

`fpl team --team-id <id>` (or `FPL_TEAMID`) shows your team. `--transfers N` (at most 3, the search grows too fast beyond) adds the best transfers. Without a login it sees your team as of the last deadline. `fpl login` adds transfers made since then, your bank, free transfers and selling prices. Logged in on fantasy.premierleague.com, run this in the browser console, then `pbpaste | fpl login`:

```js
copy(localStorage[Object.keys(localStorage).find(k => k.startsWith("oidc.user:"))])
```

The token is saved to `FPL_DATA/fpl-login.json`, readable only by you, and can act on your FPL account. Using it may sign the browser out of FPL; run `fpl login` again when it expires.

### Squad output
Candidates need at least 2.0 xP per gameweek of the lookahead (fewer at the end of the season, when fewer gameweeks are left) and 60 minutes a game on average. The squad search then tries every combination of the best few per position by xP (`CANDIDATES` in `lazyfpl/application/usecases.py`) plus the players you `--include`. Each squad shows its price and scores. SxP is the xP of the whole squad, LxP the xP of its best starting eleven (marked BIS), and CxP combines both. The schedule score counts players who meet in the same match. The team score counts players who share a team.

## Acknowledgments
Special thanks to the maintainers of the [Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) library. This invaluable resource has been instrumental in providing comprehensive and up-to-date FPL player statistics, game-week specific data, and historical performance records. Their dedication to maintaining and updating this library plays a crucial role in enhancing the capabilities of our "Fantasy Premier League Team Optimizer" and the FPL community at large. Your efforts are greatly appreciated!

