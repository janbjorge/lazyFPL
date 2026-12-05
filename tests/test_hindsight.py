from __future__ import annotations

import functools

import pytest

from research.pipeline import hindsight, shipped
from research.pipeline.weeks import Player, Week
from tests.test_season import RISERS, week

A, B = "2023-24", "2024-25"
RULE = (1.0, 2.0, 3.0)
BASE = (9.0, 8.0, 7.0)


def player(
    id_: int,
    points: float,
    *,
    rule: tuple[float, float, float] = RULE,
    cost: float | None = 50.0,
) -> Player:
    return Player(
        id=id_,
        position=0,
        team=0,
        price=50.0,
        cost=cost,
        xp={"rule": rule, "base": BASE},
        points=points,
        minutes=90.0,
    )


# A has no GW3 and B has one: a horizon of A at GW3 keeps its forecast
WEEKS = [
    Week(
        season=A,
        gameweek=1,
        players=(player(1, 10.0), player(2, 6.0), player(3, 8.0)),
        others={},
    ),
    Week(season=A, gameweek=2, players=(player(1, 4.0),), others={2: (7.0, 90.0)}),
    Week(season=B, gameweek=3, players=(player(1, 100.0),), others={}),
]


def varied(gameweek: int, risers: dict[int, float] | None = None) -> Week:
    """test_season.week() with forecast "rule" set to "base", which differs by
    player, and a keeper who does not play."""
    one = week(gameweek, risers, idle=(0,))
    return one.model_copy(
        update={
            "players": tuple(
                p.model_copy(update={"xp": p.xp | {"rule": p.xp["base"]}})
                for p in one.players
            )
        }
    )


def test_blend_at_share_zero_keeps_every_forecast() -> None:
    assert hindsight.blend(WEEKS, 0.0) == WEEKS


def test_blend_mixes_each_horizon_with_the_points_of_its_gameweek() -> None:
    blended = hindsight.blend(WEEKS, 0.25)
    assert [[p.xp["rule"] for p in one.players] for one in blended] == [
        [
            (0.75 * 1.0 + 0.25 * 10.0, 0.75 * 2.0 + 0.25 * 4.0, 3.0),  # his rows
            (0.75 * 1.0 + 0.25 * 6.0, 0.75 * 2.0 + 0.25 * 7.0, 3.0),  # others at GW2
            (0.75 * 1.0 + 0.25 * 8.0, 0.75 * 2.0, 3.0),  # no record at GW2
        ],
        [(0.75 * 1.0 + 0.25 * 4.0, 2.0, 3.0)],  # not B's GW3
        [(0.75 * 1.0 + 0.25 * 100.0, 2.0, 3.0)],  # B has no GW4
    ]
    assert all(p.xp["base"] == BASE for one in blended for p in one.players)


def test_correlation_counts_every_row_with_a_cost() -> None:
    weeks = [
        Week(
            season=A,
            gameweek=1,
            players=(
                player(1, 1.0, rule=(1.0, 0.0, 0.0)),
                player(2, 3.0, rule=(2.0, 0.0, 0.0)),
                player(3, -50.0, rule=(3.0, 0.0, 0.0), cost=None),
            ),
            others={},
        ),
        Week(
            season=A,
            gameweek=2,
            players=(player(1, 2.0, rule=(3.0, 0.0, 0.0)),),
            others={},
        ),
    ]
    # x (1, 2, 3), y (1, 3, 2): covariance 1 over the square root of 2 x 2
    assert hindsight.correlation(weeks) == pytest.approx(0.5)


def test_run_scores_every_share_against_the_shipped_forecast() -> None:
    result = hindsight.run([varied(1), varied(2)], lines={B: 50.0}, paths=1, workers=1)
    assert [arm.share for arm in result.arms] == list(hindsight.SHARES)
    assert [[(r.season, r.gameweeks) for r in arm.rows] for arm in result.arms] == [
        [(B, 2)]
    ] * len(hindsight.SHARES)
    assert (result.arms[0].gain, result.arms[0].gain_se) == (0.0, 0.0)


def test_replays_plays_an_arm_with_its_own_policy() -> None:
    # week 2 has two risers and one free transfer: the second one is a hit
    weeks = [varied(1), varied(2, RISERS)]
    played = hindsight.replays(
        {"shipped": weeks, "dear": weeks},
        paths=1,
        workers=1,
        policies={"dear": functools.partial(shipped.pick, hit=1000)},
    )
    assert {name: [one.hits for one in path] for name, (path,) in played.items()} == {
        "shipped": [0, 1],
        "dear": [0, 0],
    }
