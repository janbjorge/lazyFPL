"""The scoreboard policy `planner`: the planner that the tool ships.

It plays the first week of lazyfpl.domain.planner.plan(), so the scoreboard
measures the code that `fpl team` runs (research/PLAN.md section 4).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from lazyfpl.domain import planner
from lazyfpl.domain.ids import PlayerId, Price
from research.pipeline.season import HIT

if TYPE_CHECKING:
    from lazyfpl.domain.models import POSITIONS
    from research.pipeline.season import Bools, Floats, Ints, Rules

_POSITIONS: tuple[POSITIONS, ...] = ("GKP", "DEF", "MID", "FWD")


def pick(
    xp: Floats,
    *,
    position: Ints,
    team: Ints,
    price: Floats,
    budget: float,
    owned: Bools,
    free: int | None,
    rules: Rules,
) -> tuple[Bools, Bools, int]:
    """A season.Policy: the first week of planner.plan() over the horizons of xp.

    The problem has a Candidate per player with his index as id and xp[index]
    as his xP per week. `price` (whole tenths) is what he costs to buy and,
    for an owned player, what selling him raises. The bank is
    budget - price[owned].sum(); `free` goes in as it is.

    planner.Rules: banked is rules.banked; a hit costs season.HIT under
    rules.hits, and otherwise more than any plan gains, so none is taken.
    planner.Weights: bench is rules.bench_weight, and no decay.

    Returns the squad mask, the XI mask and the captain's index of the first
    week.
    """
    # no hits: one costs more than two plans can differ, each within 2 x sum |xP|
    hit = int(HIT) if rules.hits else 4 * math.ceil(np.abs(xp).sum()) + 1
    first = planner.plan(
        planner.Problem(
            players=tuple(
                planner.Candidate(
                    id=PlayerId(index),
                    position=_POSITIONS[position[index]],
                    team=str(team[index]),
                    xp=tuple(float(one) for one in xp[index]),
                    buy=Price(round(price[index])),
                    sell=Price(round(price[index])) if owned[index] else None,
                )
                for index in range(len(xp))
            ),
            bank=Price(round(budget - price[owned].sum())),
            free=free,
            rules=planner.Rules(banked=rules.banked, hit=hit),
            weights=planner.Weights(bench=rules.bench_weight),
        )
    ).weeks[0]
    squad = np.zeros(len(xp), dtype=bool)
    squad[[*first.xi, *first.bench]] = True
    xi = np.zeros_like(squad)
    xi[list(first.xi)] = True
    return squad, xi, first.captain
