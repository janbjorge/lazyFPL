from __future__ import annotations

import dataclasses

from lazyfpl.domain import optimizer
from lazyfpl.domain.ids import PlayerId
from tests.factories import player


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

    def search(budget: int) -> list:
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
