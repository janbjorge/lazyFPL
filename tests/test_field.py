from __future__ import annotations

from typing import Literal

import pytest

from research.pipeline import field, scoreboard
from research.pipeline.weeks import Player, Week
from tests.test_hindsight import varied

A, B, C = "2022-23", "2023-24", "2024-25"
BASE = (9.0, 8.0, 7.0)
POSITIONS: tuple[Literal[0, 1, 2, 3], ...] = (0, 1, 2, 3)


def player(
    id_: int,
    position: Literal[0, 1, 2, 3],
    xp: float,
    points: float,
    *,
    owned: float | None = 0.5,
    cost: float | None = 50.0,
) -> Player:
    return Player(
        id=id_,
        position=position,
        team=0,
        price=50.0,
        cost=cost,
        owned=owned,
        xp={"rule": (xp, xp, xp), "base": BASE},
        points=points,
        minutes=90.0,
    )


def spread(name: str, sd: float) -> Week:
    """Two players per position, forecast 1.5 and points 1.5 + sd and 1.5 - sd,
    owned by 0.75 and 0.25: every cell's variance is sd squared. And a player
    the game does not list."""
    pairs = (
        player(10 * position + index, position, 1.5, 1.5 + sign * sd, owned=owned)
        for position in POSITIONS
        for index, (sign, owned) in enumerate(((1, 0.75), (-1, 0.25)))
    )
    unlisted = player(99, 0, 1.5, 9.0, owned=None, cost=None)
    return Week(season=name, gameweek=1, players=(*pairs, unlisted), others={})


def test_variances_by_position_and_band_with_a_fallback_under_min_rows() -> None:
    keepers = [
        *(player(i, 0, 0.5, 1.5 if i % 2 else -0.5) for i in range(field.MIN)),
        player(100, 0, 2.5, 5.5),  # band 2, too few rows: residuals +3 and -3
        player(101, 0, 2.5, -0.5),
        player(102, 0, 0.5, 100.0, cost=None),  # no cost: not counted
    ]
    rest = [
        player(200 + 2 * position + index, position, 4.5, 4.5 + sign)
        for position in POSITIONS[1:]
        for index, sign in enumerate((2.0, -2.0))
    ]
    week = Week(season=A, gameweek=1, players=(*keepers, *rest), others={})
    # keepers in band 0: residuals +1 and -1, MIN of them; over all bands
    # (30 x 1 + 2 x 9) / 32 = 1.5
    assert field.variances([week]) == {
        (0, 0): 1.0,
        **{(0, band): 1.5 for band in range(1, 5)},
        **{(position, band): 4.0 for position in (1, 2, 3) for band in range(5)},
    }


def test_tilt_at_kappa_zero_keeps_every_forecast() -> None:
    weeks = [spread(A, 1.0), spread(B, 2.0)]
    assert field.tilt(weeks, 0.0) == weeks


def test_tilt_moves_the_forecast_by_the_variance_of_the_other_season() -> None:
    a, b = field.tilt([spread(A, 1.0), spread(B, 2.0)], 0.1)
    # A at B's variance 4: owned 0.75 gains 0.1 x 4 x 0.5, owned 0.25 loses it
    expected = [(1.7,) * 3, (1.3,) * 3] * 4 + [(1.5,) * 3]
    assert [p.xp["rule"] for p in a.players] == [pytest.approx(x) for x in expected]
    expected = [(1.55,) * 3, (1.45,) * 3] * 4 + [(1.5,) * 3]  # B at A's variance 1
    assert [p.xp["rule"] for p in b.players] == [pytest.approx(x) for x in expected]
    assert all(p.xp["base"] == BASE for week in (a, b) for p in week.players)
    # the points of A itself do not move A's tilt
    other, _ = field.tilt([spread(A, 3.0), spread(B, 2.0)], 0.1)
    assert [p.xp for p in other.players] == [p.xp for p in a.players]


def test_tilt_below_zero_seeks_spread() -> None:
    a, _ = field.tilt([spread(A, 1.0), spread(B, 2.0)], -0.1)
    assert [p.xp["rule"][0] for p in a.players[:2]] == pytest.approx([1.3, 1.7])


def row(name: str, above: float, total: float) -> scoreboard.Row:
    return scoreboard.Row(
        policy="planner",
        season=name,
        gameweeks=1,
        share=1.0,
        line=0.0,
        paths=(),
        total=total,
        edge=0.0,
        sd=0.0,
        above=above,
    )


def test_choose_takes_the_share_above_then_points_leaving_the_season_out() -> None:
    rows = {
        0.0: (row(A, 0.0, 900.0), row(B, 0.0, 900.0), row(C, 1.0, 900.0)),
        -0.05: (row(A, 0.5, 100.0), row(B, 0.0, 100.0), row(C, 0.0, 100.0)),
        0.05: (row(A, 0.0, 100.0), row(B, 0.5, 200.0), row(C, 0.0, 100.0)),
    }
    assert field.choose(rows, C) == 0.05  # above ties -0.05, more points
    assert field.choose(rows, A) == 0.0  # C's share above now counts


def test_choose_takes_the_first_kappa_on_a_tie() -> None:
    same = (row(A, 0.0, 1.0),)
    assert field.choose({0.0: same, 0.02: same}, B) == 0.0
    assert field.choose({0.02: same, 0.0: same}, B) == 0.02


def test_run_scores_every_kappa_against_the_line() -> None:
    def listed(name: str) -> Week:
        one = varied(1)
        return one.model_copy(
            update={
                "season": name,
                "players": tuple(
                    p.model_copy(update={"owned": (p.id % 10) / 10})
                    for p in one.players
                ),
            }
        )

    result = field.run(
        [listed(A), listed(B)], lines={A: 1000.0, B: 1000.0}, paths=1, workers=1
    )
    assert [arm.kappa for arm in result.arms] == list(field.KAPPAS)
    assert [[r.season for r in arm.rows] for arm in result.arms] == [[A, B]] * 5
    assert (result.arms[0].gain, result.arms[0].gain_se) == (0.0, 0.0)
    assert set(result.chosen) == {A, B}
    assert (result.above, result.above_zero, result.passes) == (0.0, 0.0, False)
