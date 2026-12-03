from __future__ import annotations

import collections
import dataclasses
import itertools
import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from lazyfpl.domain import planner
from lazyfpl.domain.ids import PlayerId, Price
from lazyfpl.domain.planner import Candidate, Plan, Problem, Rules, Week, Weights

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from lazyfpl.domain.models import POSITIONS

NAMES: tuple[POSITIONS, ...] = ("GKP", "DEF", "MID", "FWD")
# 20 players: 3 GKP, 6 DEF, 6 MID, 5 FWD, in six teams
POOL: tuple[POSITIONS, ...] = (
    *("GKP",) * 3,
    *("DEF",) * 6,
    *("MID",) * 6,
    *("FWD",) * 5,
)
OWNED = (0, 1, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 15, 16, 17)
STAR = PlayerId(9)  # an owned midfielder
RULES, WEIGHTS = Rules(), Weights()


def toy(
    weeks: int,
    *,
    free: int | None = 1,
    rules: Rules = RULES,
    weights: Weights = WEIGHTS,
) -> Problem:
    """The pool with seeded xP and prices: OWNED and a small bank, or with
    free None no squad and a budget that buys half of the squads."""
    rng = np.random.default_rng(7)
    xp = rng.uniform(1.0, 8.0, (len(POOL), weeks)).round(2)
    buy = rng.integers(40, 121, len(POOL))
    drop = rng.integers(0, 4, len(POOL))
    return Problem(
        players=tuple(
            Candidate(
                id=PlayerId(i),
                position=position,
                team=f"T{i % 6}",
                xp=tuple(float(value) for value in xp[i]),
                buy=Price(int(buy[i])),
                sell=(
                    Price(int(buy[i] - drop[i]))
                    if free is not None and i in OWNED
                    else None
                ),
            )
            for i, position in enumerate(POOL)
        ),
        bank=Price(15 if free is not None else 1275),
        free=free,
        rules=rules,
        weights=weights,
    )


def squads(problem: Problem) -> npt.NDArray[np.bool_]:
    """Every squad the rules allow, one row each."""
    by = [
        [i for i, one in enumerate(problem.players) if one.position == name]
        for name in NAMES
    ]
    parts = [
        itertools.combinations(ids, count)
        for ids, count in zip(by, problem.rules.squad, strict=True)
    ]
    rows = []
    for choice in itertools.product(*parts):
        chosen = [i for part in choice for i in part]
        clubs = collections.Counter(problem.players[i].team for i in chosen)
        if max(clubs.values()) <= problem.rules.per_team:
            row = np.zeros(len(problem.players), bool)
            row[chosen] = True
            rows.append(row)
    return np.array(rows)


def lineup(problem: Problem, squad: Sequence[int], week: int) -> float:
    """What plan() counts for the best XI and captain of `squad` in `week`."""
    ranked = [
        sorted(
            (problem.players[i].xp[week] for i in squad if POOL[i] == name),
            reverse=True,
        )
        for name in NAMES
    ]
    low, high = problem.rules.xi_min, problem.rules.xi_max
    best = float("-inf")
    for counts in itertools.product(
        *(range(a, b + 1) for a, b in zip(low, high, strict=True))
    ):
        if sum(counts) == 11:
            xi = [
                x for xs, count in zip(ranked, counts, strict=True) for x in xs[:count]
            ]
            bench = sum(sum(xs) for xs in ranked) - sum(xi)
            best = max(best, sum(xi) + max(xi) + problem.weights.bench * bench)
    return best


def brute(problem: Problem) -> float:
    """The best objective of plan() over 1 or 2 weeks, by trying every squad."""
    rules = problem.rules
    weeks = len(problem.players[0].xp)
    buy = np.array([one.buy for one in problem.players], float)
    owned = np.array([one.sell is not None for one in problem.players])
    sell = np.array(
        [one.buy if one.sell is None else one.sell for one in problem.players], float
    )
    every = squads(problem)
    out = ~every
    values = np.array(
        [
            [lineup(problem, np.flatnonzero(row).tolist(), week) for row in every]
            for week in range(weeks)
        ]
    )
    bought = (every & ~owned).sum(1)
    if problem.free is None:
        paid, free = np.zeros(len(every)), np.ones(len(every))
    else:
        paid = np.maximum(bought - problem.free, 0)
        free = np.minimum(np.maximum(problem.free - bought, 0) + 1, rules.banked)
    bank = problem.bank + (out & owned) @ sell - (every & ~owned) @ buy
    fits = (bank >= 0) & every[:, list(problem.include)].all(1)  # an id is an index
    first = np.where(fits, values[0] - rules.hit * paid, float("-inf"))
    if weeks == 1:
        return float(first.max())
    # from the squad of row j to that of column k
    moved = every.astype(float) @ out.T.astype(float)
    later = bank[:, None] + (every * sell) @ out.T - out.astype(float) @ (every * buy).T
    total = first[:, None] + problem.weights.decay * values[1]
    total -= rules.hit * np.maximum(moved - free[:, None], 0)
    return float(np.where(later >= 0, total, float("-inf")).max())


def value(problem: Problem, plan: Plan) -> float:
    """The objective of plan(), counted from the weeks of `plan`."""
    xp = {one.id: one.xp for one in problem.players}
    total = 0.0
    for t, week in enumerate(plan.weeks):
        points = sum(xp[i][t] for i in week.xi) + xp[week.captain][t]
        points += problem.weights.bench * sum(xp[i][t] for i in week.bench)
        total += problem.weights.decay**t * points - problem.rules.hit * week.hits
    return float(total)


def check(problem: Problem, plan: Plan) -> None:
    """Asserts that every week of `plan` obeys the rules of `problem`."""
    rules = problem.rules
    by = {one.id: one for one in problem.players}
    squad = {one.id for one in problem.players if one.sell is not None}
    bank, free = int(problem.bank), problem.free
    assert len(plan.weeks) == len(problem.players[0].xp)
    assert set(problem.include) <= set(plan.weeks[0].xi) | set(plan.weeks[0].bench)
    for t, week in enumerate(plan.weeks):
        now = set(week.xi) | set(week.bench)
        xp = {i: by[i].xp[t] for i in now}
        assert (len(week.xi), len(week.bench), len(now)) == (11, 4, 15)
        held = collections.Counter(by[i].position for i in now)
        assert held == dict(zip(NAMES, rules.squad, strict=True))
        assert (
            max(collections.Counter(by[i].team for i in now).values()) <= rules.per_team
        )
        lined = collections.Counter(by[i].position for i in week.xi)
        for name, low, high in zip(NAMES, rules.xi_min, rules.xi_max, strict=True):
            assert low <= lined[name] <= high
        assert (set(week.buys), set(week.sells)) == (now - squad, squad - now)
        assert len(week.buys) == len(set(week.buys))
        bank -= sum(by[i].buy for i in week.buys)
        bank += sum(by[i].sell or by[i].buy for i in week.sells)
        assert bank >= 0
        assert week.hits == (0 if free is None else max(len(week.buys) - free, 0))
        free = (
            1 if free is None else min(max(free - len(week.buys), 0) + 1, rules.banked)
        )
        assert week.captain in week.xi
        assert week.vice in week.xi
        assert xp[week.vice] == max(xp[i] for i in week.xi if i != week.captain)
        assert week.vice != week.captain
        assert by[week.bench[-1]].position == "GKP"
        outfield = [xp[i] for i in week.bench[:-1]]
        assert outfield == sorted(outfield, reverse=True)
        points = sum(xp[i] for i in week.xi) + xp[week.captain]
        assert week.expected == pytest.approx(points - rules.hit * week.hits)
        squad = now


def test_problem_and_plan_turn_into_json() -> None:
    problem = json.loads(json.dumps(dataclasses.asdict(toy(2))))
    assert problem["players"][1] == {
        "id": 1,
        "position": "GKP",
        "team": "T1",
        "xp": list(toy(2).players[1].xp),
        "buy": toy(2).players[1].buy,
        "sell": toy(2).players[1].sell,
    }
    assert (problem["bank"], problem["free"]) == (15, 1)
    assert problem["rules"]["squad"] == [2, 5, 5, 3]
    assert problem["weights"] == {"decay": 1.0, "bench": 0.1}
    week = Week(
        xi=tuple(PlayerId(i) for i in OWNED[:11]),
        bench=tuple(PlayerId(i) for i in OWNED[11:]),
        captain=PlayerId(0),
        vice=PlayerId(1),
        buys=(),
        sells=(),
        hits=0,
        expected=50.5,
    )
    weeks = json.loads(json.dumps(dataclasses.asdict(Plan(weeks=(week,)))))["weeks"]
    assert weeks == [
        {
            "xi": list(OWNED[:11]),
            "bench": list(OWNED[11:]),
            "captain": 0,
            "vice": 1,
            "buys": [],
            "sells": [],
            "hits": 0,
            "expected": 50.5,
        }
    ]


@pytest.mark.parametrize(
    "problem",
    [
        toy(1),
        toy(2),
        toy(2, free=2),
        toy(2, free=None),
        toy(2, weights=Weights(decay=0.8, bench=0.3)),
        # the dearest keeper, whom no plan above holds in its first week
        dataclasses.replace(toy(2), include=(PlayerId(2),)),
        dataclasses.replace(toy(2), free=None),  # a squad, and no limit this week
    ],
    ids=[
        "one week",
        "two weeks",
        "two free",
        "new squad",
        "weights",
        "include",
        "no limit",
    ],
)
def test_plan_is_as_good_as_trying_every_squad(problem: Problem) -> None:
    plan = planner.plan(problem)
    check(problem, plan)
    assert value(problem, plan) == pytest.approx(brute(problem), rel=planner.GAP)


@pytest.mark.parametrize(
    "problem",
    [toy(3), toy(3, free=None), toy(3, free=2, rules=Rules(banked=2))],
    ids=["squad", "new squad", "two banked"],
)
def test_every_week_of_a_plan_obeys_the_rules(problem: Problem) -> None:
    check(problem, planner.plan(problem))


def test_a_player_with_a_blank_this_week_does_not_start() -> None:
    problem = toy(2)
    players = tuple(
        dataclasses.replace(one, xp=(0.0, 30.0)) if one.id == STAR else one
        for one in problem.players
    )
    first, second = planner.plan(dataclasses.replace(problem, players=players)).weeks
    assert STAR not in first.xi
    assert second.captain == STAR


@pytest.mark.parametrize(("gain", "hits"), [(3.0, 0), (5.0, 1)])
def test_a_hit_is_taken_only_when_it_gains_more_than_its_cost(
    gain: float, hits: int
) -> None:
    # 15 owned players of 5.0 xP; one free transfer brings in A, the captain.
    # B is worth `gain` more than the starter he replaces, and costs a hit.
    owned: tuple[POSITIONS, ...] = tuple(
        name
        for name, count in zip(NAMES, Rules().squad, strict=True)
        for _ in range(count)
    )
    a, b = PlayerId(15), PlayerId(16)
    xp = [5.0] * 15 + [15.0, 5.0 + gain]
    problem = Problem(
        players=tuple(
            Candidate(
                id=PlayerId(i),
                position=position,
                team=f"T{i % 6}",
                xp=(xp[i],),
                buy=Price(50),
                sell=Price(50) if i < 15 else None,
            )
            for i, position in enumerate((*owned, "MID", "MID"))
        ),
        bank=Price(0),
        free=1,
    )
    (week,) = planner.plan(problem).weeks
    check(problem, planner.plan(problem))
    assert week.hits == hits
    assert set(week.buys) == ({a, b} if hits else {a})
