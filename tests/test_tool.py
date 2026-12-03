from __future__ import annotations

import numpy as np
import pytest

from research.pipeline import season, tool, toolcheck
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
    TIGHT,
    XP,
    N,
    Pick,
    rising,
    week,
)

OWNED = np.isin(np.arange(N), SQUAD)
# the squad that solve() builds at the TIGHT prices; it costs 999
BOUGHT = np.isin(np.arange(N), [0, 2, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 19, 20, 21])
# three of that squad per team, and the 7 others mostly in teams that are full
CROWDED = np.zeros(N, dtype=np.int64)
CROWDED[BOUGHT] = np.arange(15) // 3
CROWDED[~BOUGHT] = [0, 0, 1, 1, 2, 5, 6]


def indices(result: tuple[season.Bools, season.Bools, int]) -> Pick:
    squad, xi, captain = result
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
    )
    assert indices(result) == FIRST


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("bank", [0.0, 2.0, 30.0])
def test_pick_decides_as_the_tools_own_code(seed: int, bank: float) -> None:
    xp = np.random.default_rng(seed).uniform(0.0, 6.0, size=(N, 3))
    price = np.array(TIGHT)
    budget = float(price[BOUGHT].sum()) + bank
    mine = tool.pick(
        xp,
        position=POSITION,
        team=CROWDED,
        price=price,
        budget=budget,
        owned=BOUGHT,
        free=1,
        rules=PLAIN,
    )
    theirs = toolcheck.reference(
        xp.sum(1),
        position=POSITION,
        team=CROWDED,
        price=price,
        budget=budget,
        owned=BOUGHT,
    )
    assert indices(mine) == indices(theirs)


def test_reference_swaps_inside_the_bank_and_the_team_limit() -> None:
    # only defender 3 gains; only the swap for 5 keeps three of team 0, and
    # he costs 6 more than 5 raises
    value = XP.sum(1)
    value[~BOUGHT] = 0.0
    value[3] = 30.0
    price = np.array(TIGHT)
    cost = float(price[BOUGHT].sum())

    def squad(bank: float) -> list[int]:
        result = toolcheck.reference(
            value,
            position=POSITION,
            team=CROWDED,
            price=price,
            budget=cost + bank,
            owned=BOUGHT,
        )
        return indices(result)[0]

    kept = np.flatnonzero(BOUGHT).tolist()
    assert squad(5.0) == kept
    assert squad(6.0) == sorted({*kept, 3} - {5})
    assert squad(30.0) == sorted({*kept, 3} - {5})


def test_play_runs_a_season_on_the_policy() -> None:
    played = season.play([week(1), week(2, RISERS)], rules=PLAIN, policy=tool.pick)
    assert [(p.transfers, p.hits) for p in played] == [(0, 0), (1, 0)]
