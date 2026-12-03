from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from research.pipeline import season, tool
from tests.test_season import (
    FIRST,
    NOBODY,
    ONE,
    PLAIN,
    POSITION,
    PRICE,
    RISERS,
    SQUAD,
    TEAM,
    XP,
    N,
    Pick,
    rising,
    week,
)

if TYPE_CHECKING:
    from lazyfpl.domain.planner import Kind

OWNED = np.isin(np.arange(N), SQUAD)


def indices(result: tuple[season.Bools, season.Bools, int, Kind | None]) -> Pick:
    squad, xi, captain, _ = result
    return np.flatnonzero(squad).tolist(), np.flatnonzero(xi).tolist(), captain


def test_pick_takes_the_squad_of_solve_when_there_is_none() -> None:
    result = tool.pick(
        XP,
        position=POSITION,
        team=TEAM,
        price=PRICE,
        budget=season.BUDGET,
        owned=NOBODY,
        free=None,
        rules=PLAIN,
        chips=(),
    )
    assert indices(result) == FIRST


def transfer(risers: dict[int, float], free: int) -> Pick:
    return indices(
        tool.pick(
            rising(risers),
            position=POSITION,
            team=TEAM,
            price=PRICE,
            budget=float(PRICE[OWNED].sum()),
            owned=OWNED,
            free=free,
            rules=season.Rules(hits=True),
            chips=(),
        )
    )


def test_pick_makes_the_transfer_that_gains_most() -> None:
    assert transfer({8: 9.0}, 1) == ONE


def test_pick_makes_one_transfer_whatever_is_free_or_allowed() -> None:
    squad, _, _ = transfer(RISERS, 2)
    assert len(set(squad) - set(SQUAD)) == 1


def test_pick_keeps_the_squad_when_no_swap_gains() -> None:
    result = tool.pick(
        XP,
        position=POSITION,
        team=TEAM,
        price=PRICE,
        budget=float(PRICE[OWNED].sum()),
        owned=OWNED,
        free=1,
        rules=PLAIN,
        chips=(),
    )
    assert indices(result) == FIRST


def test_play_runs_a_season_on_the_policy() -> None:
    played = season.play([week(1), week(2, RISERS)], rules=PLAIN, policy=tool.pick)
    assert [(p.transfers, p.hits) for p in played] == [(0, 0), (1, 0)]
