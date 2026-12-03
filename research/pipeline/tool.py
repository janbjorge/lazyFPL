"""The scoreboard policy `tool`: the decision rule of the tool as it stands.

Until phase 3, `fpl team` ranked single transfers by the gain in xP summed
over the next three gameweeks and fielded the XI greedily. That code is
deleted (T3.4); the rule is kept here, on arrays, as the scoreboard's
baseline. It made the same squad, XI and captain as that code on 20 of 20
gameweeks (LEDGER.md, row "scoreboard (phase 2)").
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from research.pipeline.season import XI_MIN, solve

if TYPE_CHECKING:
    from collections.abc import Sequence

    from lazyfpl.domain.planner import Chip
    from research.pipeline.season import Bools, Floats, Ints, Rules

XI_SIZE = 11
MAX_PER_TEAM = 3


def lineup(value: Floats, position: Ints, squad: Bools) -> Bools:
    """The XI the tool fields from `squad`, as a mask.

    The best keeper, 3 defenders, 2 midfielders and 1 forward by `value`,
    then the best 4 of the other outfield players. A tie goes to the lower
    index.
    """
    order = np.flatnonzero(squad)
    order = order[np.argsort(-value[order], kind="stable")]
    xi = np.zeros_like(squad)
    for p, least in enumerate(XI_MIN):
        xi[order[position[order] == p][:least]] = True
    rest = order[~xi[order] & (position[order] != 0)]
    xi[rest[: XI_SIZE - int(xi.sum())]] = True
    return xi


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
    chips: Sequence[Chip],
) -> tuple[Bools, Bools, int, None]:
    """A season.Policy: the tool's rule, on value = xP summed over the horizons.

    Squad: with no squad yet (free is None), the squad of season.solve().
    Otherwise at most one transfer: of the swaps of an owned player for
    another of his position whose price difference fits in
    budget - price[owned].sum() and that leave at most 3 of a team, the one
    with the largest gain in value; none when no swap gains. `free`, `rules`
    and `chips` are not read beyond that: never a second transfer, never a
    hit, never a chip.

    XI: lineup(). Captain: the highest value in the XI.
    """
    value = xp.sum(1)
    if free is None:
        squad = solve(
            xp,
            position=position,
            team=team,
            price=price,
            budget=budget,
            owned=owned,
            free=free,
            rules=rules,
            chips=chips,
        )[0]
    else:
        squad = owned.copy()
        sold = np.flatnonzero(owned)
        clubs = np.unique(team)[:, None] == team  # club x player
        after = clubs[:, owned].sum(1)[:, None, None] + clubs[:, None, :]
        after = after - clubs[:, sold, None]  # club x sold x bought
        gain = value - value[sold, None]
        ok = (
            (position == position[sold, None])
            & ~owned
            & (price - price[sold, None] <= budget - price[owned].sum())
            & (after.max(0) <= MAX_PER_TEAM)
            & (gain > 0)
        )
        out, bought = np.nonzero(ok)
        if out.size:
            # equal gains: the order the deleted transfer search yielded them in
            first = np.lexsort(
                (bought, price[bought], out, price[sold[out]], -gain[out, bought])
            )[0]
            squad[[sold[out[first]], bought[first]]] = [False, True]
    xi = lineup(value, position, squad)
    captain = np.flatnonzero(xi)[np.argmax(value[xi])]
    return squad, xi, int(captain), None
