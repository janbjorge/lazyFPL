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

- `lazyfpl/domain`: entities (`Game`, `Player`, `Squad`) and pure logic: scoring, features and the xP rollout (`prediction`), squad search (`optimizer`) and transfer search (`transfer`). No I/O.
- `lazyfpl/application`: the use cases (`usecases`, `populate`) and the ports they need (`ports`): `Repository`, `FplSource` and `Regressor`.
- `lazyfpl/adapters`: the port implementations. `files` stores data, `fpl_api` talks to the FPL API and vaastav's history, `tinygrad_regressor` is the ML backend, `console` renders text.
- `lazyfpl/cli.py`: the composition root. It wires adapters into use cases.

## ML backend
Each player gets a small network trained with [tinygrad](https://github.com/tinygrad/tinygrad). Weights are stored as `.npz`, and predictions run in numpy, so read-only commands never start tinygrad.

## Storage
`fpl populate` writes a snapshot to `FPL_DATA` (default `~/.cache/lazyfpl`): `games.json` plus one model per player in `models/`. Populating replaces the snapshot and drops all models, so run `fpl train` after it. Data from older versions (`.database.sqlite3`) is not read; run `fpl populate` and `fpl train` once.

## Command Line Interface (CLI) Usage
```bash
# Fetch the latest data, retrain the models and print their accuracy.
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

`fpl team --team-id <id>` (or `FPL_TEAMID`) shows your team; `--transfers N` adds the best transfers. Without a login it sees your team as of the last deadline. `fpl login` adds transfers made since then, your bank, free transfers and selling prices. Logged in on fantasy.premierleague.com, run this in the browser console, then `pbpaste | fpl login`:

```js
copy(localStorage[Object.keys(localStorage).find(k => k.startsWith("oidc.user:"))])
```

The token is saved to `FPL_DATA/fpl-login.json`, readable only by you, and can act on your FPL account. Using it may sign the browser out of FPL; run `fpl login` again when it expires.

### Squad output
Each squad shows its price and scores. SxP is the xP of the whole squad, LxP the xP of its best starting eleven (marked BIS), and CxP combines both. The schedule score counts players who meet in the same match. The team score counts players who share a team.

## Acknowledgments
Special thanks to the maintainers of the [Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) library. This invaluable resource has been instrumental in providing comprehensive and up-to-date FPL player statistics, game-week specific data, and historical performance records. Their dedication to maintaining and updating this library plays a crucial role in enhancing the capabilities of our "Fantasy Premier League Team Optimizer" and the FPL community at large. Your efforts are greatly appreciated!

