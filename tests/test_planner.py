from __future__ import annotations

import collections
import dataclasses
import functools
import itertools
import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from lazyfpl.domain import planner
from lazyfpl.domain.ids import PlayerId, Price
from lazyfpl.domain.planner import (
    Candidate,
    Chip,
    Plan,
    Problem,
    Rules,
    Week,
    Weights,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from lazyfpl.domain.models import POSITIONS
    from lazyfpl.domain.planner import Kind

type Bools = npt.NDArray[np.bool_]
type Floats = npt.NDArray[np.float64]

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


def holding(
    problem: Problem,
    *kinds: Kind,
    weeks: tuple[bool, ...] | None = None,
    reserve: float = 0.0,
) -> Problem:
    """`problem` with a chip of each kind in hand, playable in `weeks`, by
    default every planned week."""
    weeks = (True,) * len(problem.players[0].xp) if weeks is None else weeks
    return dataclasses.replace(
        problem,
        chips=tuple(Chip(kind=kind, weeks=weeks, reserve=reserve) for kind in kinds),
    )


def squads(problem: Problem) -> Bools:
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


def lineup(
    problem: Problem, squad: Sequence[int], week: int, chip: Kind | None = None
) -> float:
    """What plan() counts for the best XI and captain of `squad` in `week`, with
    `chip` played."""
    captain = 2 if chip == "3xc" else 1  # the captain's xP counts once more
    share = 1.0 if chip == "bboost" else problem.weights.bench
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
            best = max(best, sum(xi) + captain * max(xi) + share * bench)
    return best


def brute(problem: Problem) -> float:
    """The best objective of plan() over 1 or 2 weeks, by trying every squad in
    each week and every way to play the chips in hand."""
    rules, chips = problem.rules, problem.chips
    weeks = len(problem.players[0].xp)
    buy = np.array([one.buy for one in problem.players], float)
    sell = np.array(
        [one.buy if one.sell is None else one.sell for one in problem.players], float
    )
    every = squads(problem)
    rows = every.astype(float)
    fits = every[:, list(problem.include)].all(1)  # an id is an index

    @functools.cache
    def points(t: int, chip: Kind | None) -> Floats:
        """What every squad counts in week t with `chip`, decayed."""
        return problem.weights.decay**t * np.array(
            [lineup(problem, np.flatnonzero(row).tolist(), t, chip) for row in every]
        )

    def week(
        t: int,
        chip: Kind | None,
        start: Bools,
        bank: Floats,
        free: Floats,
        so_far: Floats,
    ) -> tuple[Bools, Floats, Floats, Floats]:
        """Week t with `chip`, from each row of `start` (a squad, with its bank, its
        free transfers, inf for no limit, and the objective so far) to each squad:
        the squad, bank and free transfers the next week starts from, and the
        objective."""
        held = start.astype(float)
        bought = (1 - held) @ rows.T
        if chip == "freehit":  # a squad of its own, each player at his sell price
            left = bank[:, None] + (held @ sell)[:, None] - rows @ sell
        else:
            left = bank[:, None] + (held * sell) @ (1 - rows).T
            left -= (1 - held) @ (rows * buy).T
        chipped = chip in {"wildcard", "freehit"}
        paid = 0 if chipped else np.maximum(bought - free[:, None], 0)
        total = np.where(
            (left >= 0) & (fits | (t > 0)),
            so_far[:, None]
            + points(t, chip if chip in {"3xc", "bboost"} else None)
            - rules.hit * paid,
            -np.inf,
        )
        if chipped:
            after = np.where(np.isinf(free) | (not rules.chip_keeps_free), 1, free)
            after = np.broadcast_to(after[:, None], left.shape)
        else:
            after = np.where(
                np.isinf(free)[:, None],
                1,
                np.minimum(np.maximum(free[:, None] - bought, 0) + 1, rules.banked),
            )
        if chip == "freehit":  # the next week starts from the held squad
            return start, bank, after[:, 0], total.max(1)
        squad = np.broadcast_to(every, (len(start), *every.shape))
        return (
            squad.reshape(-1, every.shape[1]),
            left.ravel(),
            after.ravel(),
            total.ravel(),
        )

    best = float("-inf")
    for way in itertools.product([None, *range(len(chips))], repeat=weeks):
        played = [i for i in way if i is not None]
        if len(set(played)) < len(played) or not all(
            i is None or chips[i].weeks[t] for t, i in enumerate(way)
        ):
            continue
        state = (
            np.array([[one.sell is not None for one in problem.players]]),
            np.array([float(problem.bank)]),
            np.array([np.inf if problem.free is None else float(problem.free)]),
            np.zeros(1),
        )
        for t, i in enumerate(way):
            state = week(t, None if i is None else chips[i].kind, *state)
        best = max(best, float(state[3].max()) - sum(chips[i].reserve for i in played))
    return best


def reserves(problem: Problem, plan: Plan) -> list[float]:
    """The reserves taken by each way to match the chips played in `plan` to
    chips in hand: a different chip each time, allowed in its week."""
    played = [(t, week.chip) for t, week in enumerate(plan.weeks) if week.chip]
    return [
        sum(problem.chips[i].reserve for i in ids)
        for ids in itertools.permutations(range(len(problem.chips)), len(played))
        if all(
            problem.chips[i].kind == kind and problem.chips[i].weeks[t]
            for (t, kind), i in zip(played, ids, strict=True)
        )
    ]


def value(problem: Problem, plan: Plan) -> float:
    """The objective of plan(), counted from the weeks of `plan`."""
    xp = {one.id: one.xp for one in problem.players}
    total = 0.0
    for t, week in enumerate(plan.weeks):
        captain = 2 if week.chip == "3xc" else 1
        share = 1.0 if week.chip == "bboost" else problem.weights.bench
        points = sum(xp[i][t] for i in week.xi) + captain * xp[week.captain][t]
        points += share * sum(xp[i][t] for i in week.bench)
        total += problem.weights.decay**t * points - problem.rules.hit * week.hits
    return float(total) - min(reserves(problem, plan))


def check(problem: Problem, plan: Plan) -> None:
    """Asserts that every week of `plan` obeys the rules of `problem`."""
    rules = problem.rules
    by = {one.id: one for one in problem.players}
    squad = {one.id for one in problem.players if one.sell is not None}
    bank, free = int(problem.bank), problem.free
    assert len(plan.weeks) == len(problem.players[0].xp)
    assert set(problem.include) <= set(plan.weeks[0].xi) | set(plan.weeks[0].bench)
    assert reserves(problem, plan)  # each chip played is in hand, once, in its weeks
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
        if week.chip == "freehit":  # bought at sell prices; the held squad stays
            worth = sum(by[i].sell or by[i].buy for i in now)
            assert worth <= bank + sum(by[i].sell or by[i].buy for i in squad)
        else:
            bank -= sum(by[i].buy for i in week.buys)
            bank += sum(by[i].sell or by[i].buy for i in week.sells)
            assert bank >= 0
            squad = now
        if week.chip in {"wildcard", "freehit"}:
            assert week.hits == 0
            free = free if rules.chip_keeps_free and free is not None else 1
        else:
            assert week.hits == (0 if free is None else max(len(week.buys) - free, 0))
            free = (
                1
                if free is None
                else min(max(free - len(week.buys), 0) + 1, rules.banked)
            )
        assert week.captain in week.xi
        assert week.vice in week.xi
        assert xp[week.vice] == max(xp[i] for i in week.xi if i != week.captain)
        assert week.vice != week.captain
        assert by[week.bench[-1]].position == "GKP"
        outfield = [xp[i] for i in week.bench[:-1]]
        assert outfield == sorted(outfield, reverse=True)
        points = sum(xp[i] for i in week.xi) + xp[week.captain]
        points += xp[week.captain] if week.chip == "3xc" else 0
        points += sum(xp[i] for i in week.bench) if week.chip == "bboost" else 0
        assert week.expected == pytest.approx(points - rules.hit * week.hits)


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
            "chip": None,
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


def test_a_player_with_fewer_dominators_than_his_club_holds_stays_a_candidate() -> None:
    # four defenders of one club, each costing at most and scoring more than the
    # next: the best squad holds the first three, two of them dominated
    problem = toy(1, free=None)
    players = tuple(
        dataclasses.replace(
            one, team="TD", xp=(9.3 - 0.1 * i,), buy=Price(40 + (i - 3) // 2)
        )
        if i in {3, 4, 5, 6}
        else one
        for i, one in enumerate(problem.players)
    )
    problem = dataclasses.replace(problem, players=players)
    plan = planner.plan(problem)
    check(problem, plan)
    (week,) = plan.weeks
    assert {3, 4, 5} <= set(week.xi) | set(week.bench)
    assert value(problem, plan) == pytest.approx(brute(problem), rel=planner.GAP)


# 2 free transfers and a bank of 50: a wildcard or free hit in the first week is
# played whether the free transfers are kept after it or reset to 1
KEEP = dataclasses.replace(toy(2, free=2), bank=Price(50))
RESET = dataclasses.replace(KEEP, rules=Rules(chip_keeps_free=False))


@pytest.mark.parametrize(
    "problem",
    [
        holding(toy(1), "wildcard"),
        holding(toy(1), "freehit"),
        holding(toy(1), "bboost"),
        holding(toy(1), "3xc"),
        holding(toy(2), "wildcard"),
        holding(toy(2), "freehit"),
        holding(toy(2), "bboost"),
        holding(toy(2), "3xc"),
        holding(toy(2), "wildcard", "freehit", "bboost", "3xc", reserve=100.0),
        holding(toy(2), "3xc", weeks=(False, True)),
        holding(toy(2), "freehit", weeks=(False, True)),
        holding(toy(2), "wildcard", "3xc"),
        holding(toy(2), "freehit", "bboost"),
        holding(KEEP, "wildcard", weeks=(True, False)),
        holding(RESET, "wildcard", weeks=(True, False)),
        holding(KEEP, "freehit", weeks=(True, False)),
        holding(RESET, "freehit", weeks=(True, False)),
        dataclasses.replace(holding(toy(2), "freehit"), bank=Price(0)),
        holding(toy(2, weights=Weights(decay=0.8, bench=0.3)), "bboost", "3xc"),
        holding(toy(2, free=None), "bboost", "3xc"),
    ],
    ids=[
        "wildcard, one week",
        "freehit, one week",
        "bboost, one week",
        "3xc, one week",
        "wildcard, two weeks",
        "freehit, two weeks",
        "bboost, two weeks",
        "3xc, two weeks",
        "reserves too high",
        "3xc in the second week",
        "freehit in the second week",
        "wildcard and 3xc",
        "freehit and bboost",
        "wildcard keeps two free",
        "wildcard resets to one free",
        "freehit keeps two free",
        "freehit resets to one free",
        "freehit, owned squad, no bank",
        "weights",
        "new squad",
    ],
)
def test_plan_is_as_good_as_trying_every_way_to_play_the_chips(
    problem: Problem,
) -> None:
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


def test_the_triple_captain_is_played_in_the_week_where_the_captain_is_worth_more() -> (
    None
):
    problem = toy(2)
    players = tuple(
        dataclasses.replace(one, xp=(one.xp[0], 30.0)) if one.id == STAR else one
        for one in problem.players
    )
    problem = dataclasses.replace(problem, players=players)
    worth = [brute(holding(problem, "3xc", weeks=(t == 0, t == 1))) for t in (0, 1)]
    best = worth.index(max(worth))
    weeks = planner.plan(holding(problem, "3xc")).weeks
    assert [week.chip for week in weeks] == [
        "3xc" if t == best else None for t in (0, 1)
    ]


@pytest.mark.parametrize(("margin", "chip"), [(-1.0, "bboost"), (1.0, None)])
def test_a_bench_boost_is_held_when_its_reserve_is_above_its_gain(
    margin: float, chip: Kind | None
) -> None:
    gain = brute(holding(toy(1), "bboost")) - brute(toy(1))
    (week,) = planner.plan(holding(toy(1), "bboost", reserve=gain + margin)).weeks
    assert week.chip == chip


def test_a_wildcard_buys_beyond_the_free_transfers_without_a_hit() -> None:
    problem = holding(toy(1), "wildcard")
    # it gains, so it buys more than the one free transfer
    assert brute(problem) > brute(toy(1))
    plan = planner.plan(problem)
    check(problem, plan)
    (week,) = plan.weeks
    assert (week.chip, week.hits) == ("wildcard", 0)
    assert len(week.buys) > 1


def test_after_a_free_hit_the_squad_held_before_it_plays_again() -> None:
    # the players nobody owns are worth a lot in the first week only
    problem = toy(2)
    players = tuple(
        one if one.sell is not None else dataclasses.replace(one, xp=(20.0, 0.0))
        for one in problem.players
    )
    problem = dataclasses.replace(problem, players=players)
    chipped = holding(problem, "freehit", weeks=(True, False))
    assert brute(chipped) > brute(problem)  # so it is played
    plan = planner.plan(chipped)
    check(chipped, plan)
    first, second = plan.weeks
    owned = {one.id for one in problem.players if one.sell is not None}
    assert first.chip == "freehit"
    assert set(first.buys)
    assert set(second.xi) | set(second.bench) == (owned - set(second.sells)) | set(
        second.buys
    )
