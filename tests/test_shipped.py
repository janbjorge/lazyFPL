from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from lazyfpl.domain import planner
from research.pipeline import season, shipped
from tests.test_season import (
    NOBODY,
    POSITION,
    RISERS,
    SQUAD,
    TEAM,
    TIGHT,
    N,
    rising,
    week,
)

if TYPE_CHECKING:
    from research.pipeline.season import Bools, Floats, Policy

OWNED = np.isin(np.arange(N), SQUAD)
PRICE = np.array(TIGHT)
HITS = season.Rules(hits=True, bank=True, banked=5)


def play(policy: Policy, xp: Floats, owned: Bools, free: int | None) -> float:
    """What solve() and plan() count for the policy's pick of one week."""
    budget = float(PRICE[owned].sum()) + 1.0 if owned.any() else season.BUDGET
    squad, xi, captain = policy(
        xp,
        position=POSITION,
        team=TEAM,
        price=PRICE,
        budget=budget,
        owned=owned,
        free=free,
        rules=HITS,
    )
    assert (int(squad.sum()), int(xi.sum()), int((xi & ~squad).sum())) == (15, 11, 0)
    assert xi[captain]
    assert PRICE[squad].sum() <= budget
    paid = 0 if free is None else max(int((squad & ~owned).sum()) - free, 0)
    bench = HITS.bench_weight * xp[squad & ~xi, 0].sum()
    return float(xp[xi, 0].sum() + xp[captain, 0] + bench - season.HIT * paid)


@pytest.mark.parametrize(
    ("owned", "free"),
    [(NOBODY, None), (OWNED, 1), (OWNED, 2)],
    ids=["new squad", "one free", "two free"],
)
def test_pick_is_as_good_as_solve_over_one_week(owned: Bools, free: int | None) -> None:
    xp = rising(RISERS)[:, :1]  # one horizon: both solve the same problem
    best = play(season.solve, xp, owned, free)
    assert play(shipped.pick, xp, owned, free) == pytest.approx(
        best, rel=2 * planner.GAP
    )


def test_pick_takes_no_hit_when_the_rules_have_none() -> None:
    squad, _, _ = shipped.pick(
        rising(RISERS),
        position=POSITION,
        team=TEAM,
        price=PRICE,
        budget=float(PRICE[OWNED].sum()) + 1.0,
        owned=OWNED,
        free=1,
        rules=season.Rules(),
    )
    assert int((squad & ~OWNED).sum()) <= 1


def test_play_runs_a_season_on_the_policy() -> None:
    played = season.play(
        [week(1), week(2, RISERS)],
        rules=season.Rules(bank=True, hits=True),
        policy=shipped.pick,
    )
    assert [one.gameweek for one in played] == [1, 2]
    assert played[1].transfers >= 1
