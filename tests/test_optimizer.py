from __future__ import annotations

import collections
import dataclasses
import itertools
import random
from typing import TYPE_CHECKING

from lazyfpl.domain import optimizer
from lazyfpl.domain.ids import PlayerId
from lazyfpl.domain.squad import overall_xP, squad_price, squad_xP
from tests.factories import player

if TYPE_CHECKING:
    from lazyfpl.domain.models import POSITIONS, Player


class CountingProgress:
    def __init__(self) -> None:
        self.passes = 0

    def reset(self) -> None:
        self.passes += 1
        assert self.passes <= 1000, "too many passes"

    def update(self, n: int) -> None: ...

    def set_postfix_str(self, s: str) -> None: ...


def test_search_ends_when_fewer_squads_fit_than_asked() -> None:
    shape = [p for p, n in optimizer.SQUAD_SHAPE.items() for _ in range(n)]
    pool = [
        dataclasses.replace(
            player(0, 0), id=PlayerId(i), position=p, team=f"T{i}", price=60, xP=7.0
        )
        for i, p in enumerate(shape, 1)
    ]
    combos = optimizer.squad_combinations(pool, [])

    def search(budget: int) -> list[tuple[Player, ...]]:
        return optimizer.lineups_xp(
            combos["GKP"],
            combos["DEF"],
            combos["MID"],
            combos["FWD"],
            budget=budget,
            n_squads=3,
            progress=CountingProgress(),
        )

    assert len(search(900)) == 1
    assert search(800) == []


def test_squad_search_obeys_the_limits_and_matches_brute_force() -> None:
    # Low-numbered clubs have the best, dearest players: both limits bind.
    rng = random.Random(3)
    sizes: dict[POSITIONS, int] = {"GKP": 3, "DEF": 6, "MID": 6, "FWD": 4}
    pool = [
        dataclasses.replace(
            player(0, 0),
            id=PlayerId(i),
            position=position,
            team=f"T{(team := rng.randrange(7))}",
            price=rng.randrange(40, 70) + 7 - 2 * team,
            xP=(10 - team) + rng.randrange(0, 30) / 10,
        )
        for i, position in enumerate(p for p, n in sizes.items() for _ in range(n))
    ]
    shapes = [
        itertools.combinations([p for p in pool if p.position == pos], n)
        for pos, n in optimizer.SQUAD_SHAPE.items()
    ]
    squads = [sum(parts, ()) for parts in itertools.product(*shapes)]
    budget, n_squads = 900, 5

    def within_budget(s: tuple[Player, ...]) -> bool:
        return sum(p.price for p in s) <= budget

    def within_clubs(s: tuple[Player, ...]) -> bool:
        return max(collections.Counter(p.team for p in s).values()) <= 3

    feasible = [s for s in squads if within_budget(s) and within_clubs(s)]
    # Each limit rules squads out that the other lets through.
    assert len(feasible) < len([s for s in squads if within_budget(s)])
    assert len(feasible) < len([s for s in squads if within_clubs(s)])
    assert len(feasible) > n_squads

    combos = optimizer.squad_combinations(pool, [])
    got = optimizer.lineups_xp(
        combos["GKP"],
        combos["DEF"],
        combos["MID"],
        combos["FWD"],
        budget=budget,
        n_squads=n_squads,
        progress=CountingProgress(),
    )

    returned = [frozenset(p.id for p in s) for s in got]
    feasible_ids = {frozenset(p.id for p in s) for s in feasible}
    assert len(returned) == n_squads
    assert len(set(returned)) == n_squads
    assert set(returned) <= feasible_ids
    cutoff = min(squad_xP(s) for s in got)
    worst = min(round(overall_xP(s), 1) for s in got)
    for s in feasible:
        if squad_xP(s) >= cutoff:
            assert (
                round(overall_xP(s), 1) <= worst
                or frozenset(p.id for p in s) in returned
            )


def test_equal_xp_squads_keep_the_cheaper_one() -> None:
    shape = [p for p, n in optimizer.SQUAD_SHAPE.items() for _ in range(n)]
    pool = [
        dataclasses.replace(
            player(0, 0), id=PlayerId(i), position=p, team=f"T{i}", price=50, xP=5.0
        )
        for i, p in enumerate(shape, 1)
    ]
    # Two extra forwards, so squads with the same xP differ only in price.
    cheap, dear = (
        dataclasses.replace(pool[-1], id=PlayerId(i), team=f"T{i}", price=p)
        for i, p in ((20, 40), (21, 60))
    )
    combos = optimizer.squad_combinations([*pool[:-1], cheap, dear], [])
    got = optimizer.lineups_xp(
        combos["GKP"],
        combos["DEF"],
        combos["MID"],
        combos["FWD"],
        budget=2000,
        n_squads=1,
        progress=CountingProgress(),
    )
    assert [squad_price(s) for s in got] == [12 * 50 + 2 * 50 + 40]
