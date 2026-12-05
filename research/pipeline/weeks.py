"""Phase 2 replay data: one table per gameweek deadline.

research.pipeline.export builds the tables from the frozen harness and
stores them at OUT. Everything else in the pipeline reads them with load().
"""

from __future__ import annotations

import collections
import itertools
import pathlib
from typing import TYPE_CHECKING, Literal

import pydantic

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

OUT = (
    pathlib.Path(__file__).resolve().parents[2] / ".cache/model_eval/season/weeks.jsonl"
)
DEV = ("2022-23", "2023-24", "2024-25")
RULECHANGE = ("2025-26", 19)  # season, last gameweek: later ones are the holdout
SQUAD = (2, 5, 5, 3)  # GKP, DEF, MID, FWD in a squad
# forecast name -> its horizons; "far" is PROTOCOL.md A10's
FORECASTS: Mapping[str, int] = {"base": 3, "flags": 3, "rule": 3, "far": 6}
RHO = (1.0, 0.6, 0.5)  # of the missing chance that each horizon loses, see rule()
_FIRST = 6  # the old simulator skips GW1-5 of a season
_DEV_WEEKS = 98  # dev gameweeks from _FIRST: 2022-23 GW7 has no fixtures

type Horizons = tuple[pydantic.FiniteFloat, ...]  # this gameweek, the next, ...


class Player(pydantic.BaseModel, frozen=True):
    id: int  # the FPL player code: the same player in every season
    position: Literal[0, 1, 2, 3]  # GKP, DEF, MID, FWD
    team: int  # the harness team id
    price: pydantic.FiniteFloat  # tenths of a million: his last value, see export()
    # his price in the game at the deadline, in tenths of a million; None: the
    # game does not list him then
    cost: pydantic.FiniteFloat | None
    # the share of all managers who own him in the game at the deadline, from 0
    # to 1; None: the game does not list him then
    owned: pydantic.FiniteFloat | None = None
    xp: dict[str, Horizons]  # forecast name (FORECASTS) -> expected points
    points: pydantic.FiniteFloat  # scored in this gameweek; 0 without a row
    minutes: pydantic.FiniteFloat


class Week(pydantic.BaseModel, frozen=True):
    season: str  # "2024-25"
    gameweek: int
    players: tuple[Player, ...]  # every player with a forecast, by id
    # id -> (points, minutes) of a player without a forecast who played or
    # scored this gameweek; a squad can still hold him from an earlier week
    others: dict[int, tuple[pydantic.FiniteFloat, pydantic.FiniteFloat]]


def store(weeks: Iterable[Week], path: pathlib.Path) -> None:
    """Write one JSON line per week to `path`; make its directory; replace the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{week.model_dump_json()}\n" for week in weeks))


def load(path: pathlib.Path) -> list[Week]:
    """The weeks stored at `path`, in file order. Raises when the file is absent."""
    return [Week.model_validate_json(line) for line in path.read_text().splitlines()]


def checks(weeks: Sequence[Week]) -> dict[str, bool]:
    """What must hold for a full export, label -> holds.

    "98 dev gameweeks from GW6": the weeks of DEV with gameweek >= 6 count 98.
    "no holdout gameweek": every week is in DEV, or in the RULECHANGE season
    at or before its last gameweek.
    "every week fills a squad": every week has at least SQUAD players of
    each position.
    "every week fills a squad at its costs": the same, counting only the
    players with a cost.
    "every player with a cost has his ownership": every player whose cost is
    not None has an owned that is not None and lies in [0, 1].
    "weeks in time order, players by id": (season, gameweek) rises strictly
    over the weeks, and id rises strictly inside every week.
    "every player has every forecast at its length": every player's xp holds
    each name of FORECASTS, with as many horizons as FORECASTS gives it.
    """
    keys = [(week.season, week.gameweek) for week in weeks]
    return {
        "98 dev gameweeks from GW6": sum(
            season in DEV and gameweek >= _FIRST for season, gameweek in keys
        )
        == _DEV_WEEKS,
        "no holdout gameweek": all(
            season in DEV or (season == RULECHANGE[0] and gameweek <= RULECHANGE[1])
            for season, gameweek in keys
        ),
        "every week fills a squad": _fills(week.players for week in weeks),
        "every week fills a squad at its costs": _fills(
            [p for p in week.players if p.cost is not None] for week in weeks
        ),
        "every player with a cost has his ownership": all(
            p.owned is not None and 0 <= p.owned <= 1
            for week in weeks
            for p in week.players
            if p.cost is not None
        ),
        "weeks in time order, players by id": all(
            a < b for a, b in itertools.pairwise(keys)
        )
        and all(
            a.id < b.id for week in weeks for a, b in itertools.pairwise(week.players)
        ),
        "every player has every forecast at its length": all(
            len(p.xp.get(name, ())) == horizons
            for week in weeks
            for p in week.players
            for name, horizons in FORECASTS.items()
        ),
    }


def rule(xp: Horizons, chance: float) -> Horizons:
    """The forecast "rule" of PROTOCOL.md A9 from a player's forecast `xp`.

    Horizon h is xp[h] times 1 - (1 - chance) x RHO[h]; chance is the chance
    that he plays in the gameweek of the deadline, from 0 to 1.
    """
    keep = [1 - (1 - chance) * rho for rho in RHO]
    return xp[0] * keep[0], xp[1] * keep[1], xp[2] * keep[2]


def _fills(squads: Iterable[Iterable[Player]]) -> bool:
    """Every one of `squads` has at least SQUAD players of each position."""
    counts = [collections.Counter[int](p.position for p in squad) for squad in squads]
    return all(
        count[position] >= need
        for count in counts
        for position, need in enumerate(SQUAD)
    )
