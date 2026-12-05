"""The scoreboard policies `planner` and ChipPick: the planner that the tool ships.

They play the first week of lazyfpl.domain.planner.plan(), so the scoreboard
measures the code that `fpl team` runs (research/PLAN.md section 4).
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING

import numpy as np

from lazyfpl.domain import planner
from lazyfpl.domain.ids import PlayerId, Price
from research.pipeline.season import HIT

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from lazyfpl.domain.models import POSITIONS
    from lazyfpl.domain.planner import Kind
    from research.pipeline.season import Bools, Floats, Ints, Rules

_POSITIONS: tuple[POSITIONS, ...] = ("GKP", "DEF", "MID", "FWD")
_EVERY_WEEK = frozenset({"3xc", "bboost"})  # ChipPick offers these in every week


def problem(
    xp: Floats,
    *,
    position: Ints,
    team: Ints,
    price: Floats,
    budget: float,
    owned: Bools,
    free: int | None,
    rules: Rules,
    chips: tuple[planner.Chip, ...],
    decay: float = 1.0,
    hit: int = int(HIT),
) -> planner.Problem:
    """The planner.Problem of a season.Policy call, with `chips` in hand.

    The problem has a Candidate per player with his index as id and xp[index]
    as his xP per week. `price` (whole tenths) is what he costs to buy and,
    for an owned player, what selling him raises. The bank is
    budget - price[owned].sum(); `free` goes in as it is.

    planner.Rules: banked is rules.banked; a hit costs `hit` under rules.hits
    (the game charges season.HIT whatever the plan counts), and otherwise
    more than any plan gains, so none is taken.
    planner.Weights: bench is rules.bench_weight, and `decay` (1.0: no decay).
    """
    # no hits: one costs more than two plans can differ, each within 2 x sum |xP|
    counted = hit if rules.hits else 4 * math.ceil(np.abs(xp).sum()) + 1
    return planner.Problem(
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
        chips=chips,
        rules=planner.Rules(banked=rules.banked, hit=counted),
        weights=planner.Weights(decay=decay, bench=rules.bench_weight),
    )


def first_week(
    plan: planner.Plan, players: int
) -> tuple[Bools, Bools, int, Kind | None]:
    """The first week of a plan of problem(), as a season.Policy returns it for
    `players` players: the squad mask, the XI mask, the captain's index and
    the chip."""
    first = plan.weeks[0]
    squad = np.zeros(players, dtype=bool)
    squad[[*first.xi, *first.bench]] = True
    xi = np.zeros_like(squad)
    xi[list(first.xi)] = True
    return squad, xi, first.captain, first.chip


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
    chips: Sequence[planner.Chip],
    decay: float = 1.0,
    hit: int = int(HIT),
) -> tuple[Bools, Bools, int, None]:
    """A season.Policy: the first week of planner.plan() of problem() with no
    chip, week t of the plan counting decay ** t and a paid transfer `hit`
    points under rules.hits. `chips` is not read: no chip is played.

    Returns the squad mask, the XI mask and the captain's index of the first
    week, and None for the chip.
    """
    del chips
    squad, xi, captain, _ = first_week(
        planner.plan(
            problem(
                xp,
                position=position,
                team=team,
                price=price,
                budget=budget,
                owned=owned,
                free=free,
                rules=rules,
                chips=(),
                decay=decay,
                hit=hit,
            )
        ),
        len(xp),
    )
    return squad, xi, captain, None


@dataclasses.dataclass(frozen=True, kw_only=True)
class ChipPick:
    """A season.Policy: pick() with the chips in hand in its problem().

    "3xc" and "bboost" are in hand in the weeks given; "wildcard" and
    "freehit" in the first week only, and not at all when they cannot be
    played in it. A chip's reserve is its Chip.reserve (0.0 or 1.0, see
    season.Policy) times reserves[its kind]. Returns the first week of the
    plan with its chip; with no chips, what pick() returns.
    """

    reserves: Mapping[Kind, float]  # kind -> points

    def __call__(
        self,
        xp: Floats,
        *,
        position: Ints,
        team: Ints,
        price: Floats,
        budget: float,
        owned: Bools,
        free: int | None,
        rules: Rules,
        chips: Sequence[planner.Chip],
    ) -> tuple[Bools, Bools, int, Kind | None]:
        # shortcut: a wildcard or free hit only in the first week, as a whole offer
        # is 1.7 times slower (T4.1c); offer it in every week when solves are faster
        first = (True, *(False,) * (xp.shape[1] - 1))
        offered = tuple(
            planner.Chip(
                kind=one.kind,
                weeks=one.weeks if one.kind in _EVERY_WEEK else first,
                reserve=one.reserve * self.reserves[one.kind],
            )
            for one in chips
            if one.kind in _EVERY_WEEK or one.weeks[0]
        )
        return first_week(
            planner.plan(
                problem(
                    xp,
                    position=position,
                    team=team,
                    price=price,
                    budget=budget,
                    owned=owned,
                    free=free,
                    rules=rules,
                    chips=offered,
                )
            ),
            len(xp),
        )
