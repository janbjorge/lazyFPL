from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from research.pipeline import weeks
from research.pipeline.weeks import Player, Week

if TYPE_CHECKING:
    import pathlib

POSITIONS: tuple[Literal[0, 1, 2, 3], ...] = (0, 1, 2, 3)


def player(number: int, position: Literal[0, 1, 2, 3]) -> Player:
    return Player(
        id=number,
        position=position,
        team=number % 20,
        price=45.0,
        cost=45.0,
        owned=0.375,
        xp={
            "base": (2.0, 1.5, 0.0),
            "flags": (1.0, 1.0, 1.0),
            "rule": (1.0, 1.2, 0.0),
            "far": (1.0, 1.2, 0.0, 0.5, 0.5, 0.5),
        },
        points=float(number),
        minutes=90.0,
    )


def week(season: str, gameweek: int, *, drop: int = 0, unlisted: int = 0) -> Week:
    squad = [
        position
        for position, count in zip(POSITIONS, weeks.SQUAD, strict=True)
        for _ in range(count)
    ]
    players = tuple(
        player(10 + i, position).model_copy(
            update={"cost": None} if i < unlisted else {}
        )
        for i, position in enumerate(squad)
    )
    return Week(
        season=season,
        gameweek=gameweek,
        players=players[drop:],
        others={7: (6.0, 90.0)},
    )


COSTS = "every week fills a squad at its costs"
FORECASTS = "every player has every forecast at its length"
GOOD = "no holdout gameweek", "every week fills a squad", COSTS, FORECASTS
ORDER = "weeks in time order, players by id"
OWNED = "every player with a cost has his ownership"


def test_load_returns_what_store_wrote(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "season" / "weeks.jsonl"
    stored = [week("2024-25", 38), week("2025-26", 1)]
    weeks.store(stored, path)
    assert weeks.load(path) == stored
    weeks.store(stored[:1], path)
    assert weeks.load(path) == stored[:1]


def test_checks_pass_on_ordered_weeks_inside_the_replay_seasons() -> None:
    result = weeks.checks(
        [week("2024-25", 38), week("2025-26", 1), week("2025-26", 19)]
    )
    assert [result[label] for label in (*GOOD, ORDER)] == [True] * 5
    assert not result["98 dev gameweeks from GW6"]


def test_checks_count_the_dev_gameweeks_from_six() -> None:
    dev = [week(season, gameweek) for season in weeks.DEV for gameweek in range(5, 39)]
    assert not weeks.checks(dev)["98 dev gameweeks from GW6"]
    assert weeks.checks(dev[:6] + dev[7:])["98 dev gameweeks from GW6"]


def test_checks_fail_on_a_holdout_week_a_short_squad_and_a_wrong_order() -> None:
    assert not weeks.checks([week("2025-26", 20)])["no holdout gameweek"]
    assert not weeks.checks([week("2026-27", 1)])["no holdout gameweek"]
    assert not weeks.checks([week("2024-25", 1, drop=1)])["every week fills a squad"]
    unlisted = weeks.checks([week("2024-25", 1, unlisted=1)])
    assert (unlisted["every week fills a squad"], unlisted[COSTS]) == (True, False)
    assert not weeks.checks([week("2024-25", 2), week("2024-25", 1)])[ORDER]
    late = week("2024-25", 1)
    swapped = late.model_copy(update={"players": late.players[::-1]})
    assert not weeks.checks([swapped])[ORDER]
    bare = week("2024-25", 1)
    for xp in (
        {"base": (2.0, 1.5, 0.0)},
        {**bare.players[0].xp, "far": (1.0, 1.0, 1.0)},  # "far" has 6 horizons
    ):
        first = bare.players[0].model_copy(update={"xp": xp})
        short = bare.model_copy(update={"players": (first, *bare.players[1:])})
        assert not weeks.checks([short])[FORECASTS]


def test_checks_want_the_ownership_of_every_player_with_a_cost() -> None:
    listed = week("2024-25", 1, unlisted=1)  # players[0] has no cost
    assert weeks.checks([listed])[OWNED]
    for owned in (None, 1.5):
        first = listed.players[1].model_copy(update={"owned": owned})
        bad = listed.model_copy(
            update={"players": (listed.players[0], first, *listed.players[2:])}
        )
        assert not weeks.checks([bad])[OWNED]
