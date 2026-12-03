"""The scoreboard policy `tool`: the decision rule of the tool as it stands.

`fpl team` ranks single transfers by the gain in xP summed over the next
three gameweeks, and best_lineup() fields the XI greedily. The rule is
rebuilt here on arrays, so the baseline outlives the old search (T3.4).
research.pipeline.toolcheck compares it with the tool's own code.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from research.pipeline.season import XI_MIN, solve

if TYPE_CHECKING:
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
) -> tuple[Bools, Bools, int]:
    """A season.Policy: the tool's rule, on value = xP summed over the horizons.

    Squad: with no squad yet (free is None), the squad of season.solve().
    Otherwise at most one transfer: of the swaps of an owned player for
    another of his position whose price difference fits in
    budget - price[owned].sum() and that leave at most 3 of a team, the one
    with the largest gain in value; none when no swap gains. `free` and
    `rules` are not read beyond that: never a second transfer, never a hit.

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
            # equal gains: the order lazyfpl's transfer() yields them in
            first = np.lexsort(
                (bought, price[bought], out, price[sold[out]], -gain[out, bought])
            )[0]
            squad[[sold[out[first]], bought[first]]] = [False, True]
    xi = lineup(value, position, squad)
    captain = np.flatnonzero(xi)[np.argmax(value[xi])]
    return squad, xi, int(captain)
