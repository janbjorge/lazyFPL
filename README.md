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

- `lazyfpl/domain`: entities (`Game`, `Player`) and pure logic: scoring, as-of features (`history`, `features`, `team_share`), xP (`prediction`) and the planner (`planner`). No I/O.
- `lazyfpl/application`: the use cases (`usecases`, `populate`) and the ports they need (`ports`): `Repository`, `FplSource` and `Regressor`.
- `lazyfpl/adapters`: the port implementations. `files` stores data, `fpl_api` talks to the FPL API and vaastav's history, `ridge_regressor` is the ML backend, `console` renders text.
- `lazyfpl/cli.py`: the composition root. It wires adapters into use cases.

## ML backend
One ridge regression, in numpy, is pooled over every player-fixture since 2020-21, including players who have left. Its features are as of each kickoff: points and minutes form, team attack and defence ratings, a minutes model, and a team-then-share expected-points estimate (team Poisson rates, the player's share of his team's goals and assists, the FPL scoring table). A player's xP is the sum of its predictions over the next `FPL_LOOKAHEAD` gameweeks whose deadline has not passed: a double gameweek counts both fixtures, a blank counts 0.

The model is trained only on players who appeared in at least one of their team's last 5 matches. A player outside that group, for example one back from a long injury or a player whose last appearances were at the end of last season, gets the team-then-share estimate instead, never below 0. `fpl players` marks such players with `*` in the `Est` column. News, injuries and suspensions are not in the model, but FPL's availability flag lowers a player's xP after it (`fpl update` refreshes the flag); use `--no-news` to leave out players with news attached.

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

# Plan a new squad within 100.0m that includes Haaland and leaves out Arsenal.
fpl squad --budget 1000 --include Haaland --exclude Arsenal

# Plan your team's transfers, lineup and captain. Needs `fpl login`.
fpl team --include Salah --exclude Arsenal

# Plan the shadow team's next gameweek and record it in the forward log.
# Run it before each deadline, after `fpl update`.
fpl shadow

# Score the shadow team's finished gameweeks.
fpl log
```

`fpl squad` and `fpl team` plan the next `FPL_LOOKAHEAD` gameweeks in one go: transfers, starting eleven, bench order, captain and vice. Act only on the first gameweek. Run the command again the next gameweek, when the forecasts have moved.

They print the first gameweek in full: its expected points, its transfers and a table of the 15 players. In the `Role` column, `C` is the captain, `V` the vice and `1` to `4` the bench in order. `GW` is the player's xP in that gameweek. Each later gameweek is one line: its expected points and the transfers the plan makes then. A transfer beyond the free ones costs 4 points, shown as a hit.

`fpl squad` plans a new squad that costs at most `--budget`. On both commands, `--include` takes a webname or full name that matches one player: the first gameweek's squad holds him. `--exclude` takes a webname or team name: those players are never bought. A name that matches nothing, or an ambiguous one, is an error.

`fpl team --team-id <id>` (or `FPL_TEAMID`) needs `fpl login` first: the plan needs your selling prices, bank and free transfers. Without a login it stops and says so. Logged in on fantasy.premierleague.com, run this in the browser console, then `pbpaste | fpl login`:

```js
copy(localStorage[Object.keys(localStorage).find(k => k.startsWith("oidc.user:"))])
```

The token is saved to `FPL_DATA/fpl-login.json`, readable only by you, and can act on your FPL account. Using it may sign the browser out of FPL; run `fpl login` again when it expires.

The shadow team is the tool's own team on paper, not yours, so `fpl shadow` needs no login. Its first run in a season picks a new squad within 100.0m; each later run carries that squad on and plans its transfers, lineup and captain. From its second gameweek on it also plays the season's chips (wildcard, free hit, bench boost, triple captain), each when the plan gains more from it now than it is likely to later, and the plan names the chip a week plays. Run `fpl update` and then `fpl shadow` before each deadline. It prints the plan as `fpl squad` does. A second run before the same deadline plans the gameweek again and replaces its entry; after the deadline it refuses.

`fpl log` prints a row per finished gameweek and a total. `Points` is what the shadow team scored by the game's rules (auto-subs, the vice when the captain did not play, 4 points a hit), `xP` what the plan expected, `Average` the average manager's score and `Edge` points minus average. `Line` is what the manager on the top-1% rank gained that gameweek and `To line` points minus that; both stay blank until `fpl shadow` has run for the next gameweek. The log is the file `decisions.jsonl` in `FPL_DATA`.

## Acknowledgments
Special thanks to the maintainers of the [Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) library. This invaluable resource has been instrumental in providing comprehensive and up-to-date FPL player statistics, game-week specific data, and historical performance records. Their dedication to maintaining and updating this library plays a crucial role in enhancing the capabilities of our "Fantasy Premier League Team Optimizer" and the FPL community at large. Your efforts are greatly appreciated!

