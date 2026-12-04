from __future__ import annotations

import pytest

from research.pipeline import horizon
from research.pipeline.season import Played

A, B = "2023-24", "2024-25"


def played(
    name: str, points: float, flags: float, rule: float, base: float, hits: int = 0
) -> Played:
    return Played(
        season=name,
        gameweek=1,
        points=points,
        xi=points,
        autosubs=0.0,
        captain=0.0,
        transfers=hits,
        hits=hits,
        valued={"flags": flags, "rule": rule, "base": base},
    )


def path(a: float, b: float) -> list[Played]:
    """A path of one gameweek in A and one in B, with these realised points."""
    return [played(A, a, 0.0, 0.0, 0.0), played(B, b, 0.0, 0.0, 0.0)]


def test_choose_sums_the_points_of_the_other_seasons_over_the_paths() -> None:
    six = {
        0.75: [path(10.0, 5.0), path(10.0, 6.0)],
        # B: best on path 0, not in the sum; A: ties with 0.75
        0.84: [path(11.0, 9.0), path(9.0, 1.0)],
    }
    assert horizon.choose(six, A) == 0.75
    assert horizon.choose(six, B) == 0.75  # the first decay on a tie
    assert horizon.choose({0.84: six[0.84], 0.75: six[0.75]}, B) == 0.84


def test_report_scores_each_season_at_the_decay_of_the_others() -> None:
    three = [
        [played(A, 50.0, 30.0, 40.0, 45.0), played(B, 60.0, 35.0, 45.0, 50.0)],
        [played(A, 40.0, 30.0, 40.0, 45.0), played(B, 50.0, 35.0, 45.0, 50.0)],
    ]
    six = {
        0.75: [
            [played(A, 54.0, 32.0, 39.0, 44.0), played(B, 58.0, 36.0, 44.0, 49.0)],
            [played(A, 42.0, 31.0, 38.0, 43.0), played(B, 50.0, 36.0, 44.0, 49.0)],
        ],
        0.84: [
            [
                played(A, 52.0, 33.0, 39.0, 44.0, hits=1),
                played(B, 64.0, 37.0, 44.0, 49.0),
            ],
            [played(A, 40.0, 33.0, 38.0, 43.0), played(B, 54.0, 37.0, 44.0, 49.0)],
        ],
    }
    result = horizon.report(three, six)
    # A at 0.84 (B scores more there), B at 0.75 (A scores more there)
    assert [(one.season, one.decay, one.gameweeks) for one in result.lines] == [
        (A, 0.84, 1),
        (B, 0.75, 1),
        ("all", None, 2),
    ]
    # with two paths the standard error is half the gap of their differences
    assert [
        (
            one.points,
            one.points_se,
            one.flags,
            one.flags_se,
            one.rule,
            one.rule_se,
            one.base,
            one.base_se,
            one.hits_three,
            one.hits_six,
        )
        for one in result.lines
    ] == [
        pytest.approx((1.0, 1.0, 3.0, 0.0, -1.5, 0.5, -1.5, 0.5, 0.0, 0.5)),
        pytest.approx((-1.0, 1.0, 1.0, 0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0)),
        pytest.approx((0.0, 0.0, 2.0, 0.0, -1.25, 0.25, -1.25, 0.25, 0.0, 0.25)),
    ]
    assert [(one.decay, one.points, one.flags) for one in result.decays] == [
        (0.75, pytest.approx(1.0), pytest.approx(1.25)),
        (0.84, pytest.approx(2.5), pytest.approx(2.5)),
    ]
    assert result.passes


@pytest.mark.parametrize(
    ("points", "flags", "passes"),
    [(50.0, 31.0, True), (49.0, 32.0, False), (50.0, 30.5, False), (51.0, 32.0, True)],
)
def test_report_passes_when_flags_gain_the_gate_and_points_do_not_fall(
    points: float, flags: float, passes: bool
) -> None:
    three = [[played(A, 50.0, 30.0, 40.0, 45.0)]]
    six = {1.0: [[played(A, points, flags, 30.0, 30.0)]]}
    assert horizon.report(three, six).passes is passes
