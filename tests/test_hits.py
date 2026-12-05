from __future__ import annotations

import pytest

from research.pipeline import hits, season
from research.pipeline.season import Played
from tests.test_hindsight import varied

A, B, C, D = "2021-22", "2022-23", "2023-24", "2024-25"
LINES = dict.fromkeys((A, B, C, D), 0.0)


def path(*gains: float, hits: int = 0) -> list[Played]:
    """One gameweek per season A to D, scoring 50 plus its gain, with `hits`
    paid transfers and the points as its value by "flags" and "base"."""
    return [
        Played(
            season=name,
            gameweek=1,
            points=50.0 + gain,
            xi=50.0 + gain,
            autosubs=0.0,
            captain=0.0,
            transfers=hits,
            hits=hits,
            valued=dict.fromkeys(("flags", "base"), 50.0 + gain),
        )
        for name, gain in zip((A, B, C, D), gains, strict=True)
    ]


BASE = [path(0.0, 0.0, 0.0, 0.0, hits=1)] * 2  # price 4, two seeds


def test_choose_takes_the_most_points_leaving_the_season_out() -> None:
    played = {
        4: [path(10.0, 10.0, 10.0, 0.0)] * 2,
        6: [path(30.0, 0.0, 0.0, 0.0)] * 2,
        8: [path(0.0, 0.0, 25.0, 0.0)] * 2,
    }
    assert hits.choose(played, C) == 6  # A and B: 20, 30, 0 per path
    assert hits.choose(played, A) == 8  # B and C: 20, 0, 25
    assert hits.choose(played, B) == 6  # A and C: 20, 30, 25


def test_choose_takes_the_first_price_on_a_tie() -> None:
    same = [path(1.0, 1.0, 1.0, 1.0)]
    assert hits.choose({4: same, 6: same}, A) == 4
    assert hits.choose({6: same, 4: same}, A) == 6


def test_report_passes_at_two_se_above_zero_in_three_seasons() -> None:
    more = [path(1.0, 1.0, 1.0, -0.2), path(1.2, 1.2, 1.2, -0.2)]
    result = hits.report({4: BASE, 8: more}, lines=LINES)
    assert [(arm.price, arm.hits, arm.gain) for arm in result.arms] == [
        (4, 1.0, 0.0),
        (8, 0.0, pytest.approx(0.775)),
    ]
    assert [(one.price, one.gain) for one in result.seasons] == [
        (8, pytest.approx(1.1)),
        (8, pytest.approx(1.1)),
        (8, pytest.approx(1.1)),
        (8, pytest.approx(-0.2)),
    ]
    # paths +2.8 and +3.4 over 4 gameweeks: 0.7 and 0.85
    assert (result.gain, result.gain_se) == (pytest.approx(0.775), pytest.approx(0.075))
    assert result.net == pytest.approx(result.gain + season.HIT)  # no hit at 8
    assert (result.positive, result.passes) == (3, True)


def test_report_fails_under_two_se() -> None:
    noisy = [path(3.0, 3.0, 3.0, 3.0), path(-2.0, -2.0, -2.0, -2.0)]
    result = hits.report({4: BASE, 8: noisy}, lines=LINES)
    assert (result.gain, result.gain_se) == (pytest.approx(0.5), pytest.approx(2.5))
    assert (result.positive, result.passes) == (4, False)


def test_report_fails_with_fewer_than_three_seasons_above_zero() -> None:
    result = hits.report({4: BASE, 8: [path(1.0, 1.0, -0.1, -0.1)] * 2}, lines=LINES)
    assert (result.gain, result.gain_se) == (pytest.approx(0.45), 0.0)
    assert (result.positive, result.passes) == (2, False)


def test_report_plays_each_season_at_its_price() -> None:
    played = {4: BASE, 6: [path(1.0, 1.0, 1.0, -3.0)] * 2}
    played[8] = [path(-1.0, 0.0, 2.0, 5.0)] * 2
    result = hits.report(played, lines=LINES)
    assert [one.price for one in result.seasons] == [8, 8, 8, 6]
    assert result.gain == pytest.approx((-1.0 + 0.0 + 2.0 - 3.0) / 4)


def test_run_scores_every_price_against_price_four() -> None:
    result = hits.run([varied(1)], lines={D: 50.0}, paths=1, workers=1)
    assert [arm.price for arm in result.arms] == list(hits.PRICES)
    assert [[r.season for r in arm.rows] for arm in result.arms] == [[D]] * 4
    assert (result.arms[0].gain, result.arms[0].net) == (0.0, 0.0)
