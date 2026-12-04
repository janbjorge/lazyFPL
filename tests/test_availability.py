from __future__ import annotations

import pytest

from research.pipeline import availability, weeks
from research.pipeline.season import Played

A, B = "2023-24", "2024-25"


def played(
    name: str, points: float, base: float, flags: float, hits: int = 0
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
        valued={"base": base, "flags": flags},
    )


def test_rule_keeps_a_sure_starter_and_cuts_by_rho() -> None:
    xp = (4.0, 3.0, 2.0)
    assert weeks.rule(xp, 1.0) == xp
    assert weeks.rule(xp, 0.0) == pytest.approx((0.0, 0.4 * 3.0, 0.5 * 2.0))
    assert weeks.rule(xp, 0.5) == pytest.approx((2.0, 0.7 * 3.0, 0.75 * 2.0))


def test_report_pairs_the_paths_by_seed_per_season_and_over_all() -> None:
    base = [
        [played(A, 50.0, 40.0, 30.0), played(B, 60.0, 45.0, 35.0, hits=1)],
        [played(A, 40.0, 40.0, 30.0), played(B, 50.0, 45.0, 35.0)],
    ]
    rule = [
        [played(A, 54.0, 39.0, 31.0, hits=1), played(B, 62.0, 44.0, 36.0, hits=1)],
        [played(A, 41.0, 38.0, 31.0), played(B, 51.0, 43.0, 31.0)],
    ]
    result = availability.report(base, rule)
    assert [(one.season, one.gameweeks) for one in result.lines] == [
        (A, 1),
        (B, 1),
        ("all", 2),
    ]
    # with two paths the standard error is half the gap of their differences
    assert [
        (
            one.points,
            one.points_se,
            one.base,
            one.base_se,
            one.flags,
            one.flags_se,
            one.hits_base,
            one.hits_rule,
        )
        for one in result.lines
    ] == [
        pytest.approx((2.5, 1.5, -1.5, 0.5, 1.0, 0.0, 0.0, 0.5)),
        pytest.approx((1.5, 0.5, -1.5, 0.5, -1.5, 2.5, 0.5, 0.5)),
        pytest.approx((2.0, 1.0, -1.5, 0.5, -0.25, 1.25, 0.25, 0.5)),
    ]
    assert not result.passes  # flags fell


@pytest.mark.parametrize(
    ("points", "flags", "passes"),
    [(50.0, 30.0, True), (51.0, 29.0, False), (49.0, 31.0, False), (51.0, 31.0, True)],
)
def test_report_passes_when_points_and_flags_do_not_fall(
    points: float, flags: float, passes: bool
) -> None:
    base = [[played(A, 50.0, 40.0, 30.0)]]
    rule = [[played(A, points, 35.0, flags)]]
    assert availability.report(base, rule).passes is passes
