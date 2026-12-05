from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import numpy as np
import pytest

from lazyfpl.domain import planner
from research.pipeline import season, shipped
from tests.test_season import (
    KINDS,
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
    squad, xi, captain, _ = policy(
        xp,
        position=POSITION,
        team=TEAM,
        price=PRICE,
        budget=budget,
        owned=owned,
        free=free,
        rules=HITS,
        chips=(),
    )
    assert (int(squad.sum()), int(xi.sum()), int((xi & ~squad).sum())) == (15, 11, 0)
    assert xi[captain]
    assert PRICE[squad].sum() <= budget
    paid = 0 if free is None else max(int((squad & ~owned).sum()) - free, 0)
    bench = HITS.bench_weight * xp[squad & ~xi, 0].sum()
    return float(xp[xi, 0].sum() + xp[captain, 0] + bench - season.HIT * paid)


def test_problem_counts_hit_for_a_paid_transfer_under_rules_hits() -> None:
    xp = rising(RISERS)
    problem = functools.partial(
        shipped.problem,
        xp,
        position=POSITION,
        team=TEAM,
        price=PRICE,
        budget=float(PRICE[OWNED].sum()) + 1.0,
        owned=OWNED,
        free=1,
        chips=(),
    )
    assert problem(rules=HITS).rules.hit == season.HIT
    assert problem(rules=HITS, hit=8).rules.hit == 8
    # no hits: one costs more than two plans can differ, each within 2 x sum |xP|
    plain = season.Rules()
    assert problem(rules=plain, hit=8).rules.hit == problem(rules=plain).rules.hit
    assert problem(rules=plain).rules.hit > 4 * np.abs(xp).sum()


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
    squad, _, _, _ = shipped.pick(
        rising(RISERS),
        position=POSITION,
        team=TEAM,
        price=PRICE,
        budget=float(PRICE[OWNED].sum()) + 1.0,
        owned=OWNED,
        free=1,
        rules=season.Rules(),
        chips=(),
    )
    assert int((squad & ~OWNED).sum()) <= 1


def test_pick_counts_week_t_of_the_plan_by_decay_to_the_t() -> None:
    # 9 (DEF) and 16 (MID) score only in week 2, and week 2 has one free transfer
    xp = rising({})[:, :2]
    xp[[9, 16]] = [0.0, 30.0]

    def squad(decay: float) -> Bools:
        return shipped.pick(
            xp,
            position=POSITION,
            team=TEAM,
            price=np.full(N, 50.0),  # the budget holds any squad
            budget=season.BUDGET,
            owned=NOBODY,
            free=None,
            rules=season.Rules(),
            chips=(),
            decay=decay,
        )[0]

    assert squad(1.0)[[9, 16]].any()  # one is bought now, for week 2
    assert not squad(0.0)[[9, 16]].any()  # week 2 counts 0: the best week 1


def test_play_runs_a_season_on_the_policy() -> None:
    played = season.play(
        [week(1), week(2, RISERS)],
        rules=season.Rules(bank=True, hits=True),
        policy=shipped.pick,
    )
    assert [one.gameweek for one in played] == [1, 2]
    assert played[1].transfers >= 1


def test_chip_pick_without_chips_is_pick() -> None:
    policies: tuple[Policy, ...] = (shipped.pick, shipped.ChipPick(reserves={}))
    plain, chipped = (
        (squad.tolist(), xi.tolist(), captain, chip)
        for squad, xi, captain, chip in (
            policy(
                rising(RISERS),
                position=POSITION,
                team=TEAM,
                price=PRICE,
                budget=float(PRICE[OWNED].sum()) + 1.0,
                owned=OWNED,
                free=1,
                rules=HITS,
                chips=(),
            )
            for policy in policies
        )
    )
    assert chipped == plain


@pytest.mark.parametrize(
    ("reserve", "plays"), [(1000.0, False), (0.0, True)], ids=["too high", "zero"]
)
def test_chip_pick_plays_a_chip_only_when_it_gains_its_reserve(
    reserve: float, *, plays: bool
) -> None:
    played = season.play(
        [week(1), week(2, RISERS), week(3, RISERS)],
        rules=season.Rules(chips=True),
        policy=shipped.ChipPick(reserves=dict.fromkeys(KINDS, reserve)),
    )
    assert any(one.chip is not None for one in played) == plays
