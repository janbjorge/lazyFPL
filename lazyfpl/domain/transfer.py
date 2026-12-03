"""Transfer search: swaps of up to n players that raise squad xP."""

from __future__ import annotations

import collections
import itertools
from typing import TYPE_CHECKING, NamedTuple

from lazyfpl.domain.optimizer import PositionCombination
from lazyfpl.domain.squad import MAX_PER_TEAM, squad_price, squad_xP

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from lazyfpl.domain.ids import Price
    from lazyfpl.domain.models import Player


class Transfer(NamedTuple):
    bought: PositionCombination
    sold: PositionCombination


def transfer(
    current: Sequence[Player],
    pool: Sequence[Player],
    add: Sequence[Player],
    max_transfers: int,
    bank: Price,
) -> Generator[Transfer]:
    """Generates transfer options for a given squad within specified
    constraints and preferences. Each costs at most the bank plus what the sold
    players raise."""

    sold = {
        n: tuple(
            PositionCombination(squad_price(c), squad_xP(c), c)
            for c in sorted(
                itertools.combinations(current, n),
                key=squad_price,
            )
        )
        for n in range(1, max_transfers + 1)
    }

    by_position: dict[str, list[Player]] = collections.defaultdict(list)
    for p in pool:
        if p not in current:
            by_position[p.position].append(p)

    buys: dict[tuple[str, ...], tuple[PositionCombination, ...]] = {}

    def bought_for(positions: tuple[str, ...]) -> tuple[PositionCombination, ...]:
        """Buys filling exactly these positions, sorted by price."""
        if positions not in buys:
            per_position = [
                list(itertools.combinations(by_position[position], n))
                for position, n in collections.Counter(positions).items()
            ]
            buys[positions] = tuple(
                c
                for c in sorted(
                    (
                        PositionCombination(squad_price(c), squad_xP(c), c)
                        for parts in itertools.product(*per_position)
                        for c in [tuple(itertools.chain.from_iterable(parts))]
                    ),
                    key=lambda c: c.price,
                )
                if all(a in c.players for a in add)
            )
        return buys[positions]

    current_team_tally = collections.Counter(p.team for p in current)

    for sold_combinations in sold.values():
        for sold_combination in sold_combinations:
            bought_combinations = bought_for(
                tuple(sorted(p.position for p in sold_combination.players))
            )
            if not bought_combinations:
                continue
            if bought_combinations[0].price - sold_combination.price > bank:
                continue

            for bought_combination in bought_combinations:
                if bought_combination.xP < sold_combination.xP:
                    continue

                # Sorted by price: every later combination costs more.
                if bought_combination.price - sold_combination.price > bank:
                    break

                team_tally = (
                    current_team_tally
                    + collections.Counter(p.team for p in bought_combination.players)
                    - collections.Counter(p.team for p in sold_combination.players)
                )
                if max(team_tally.values()) > MAX_PER_TEAM:
                    continue

                yield Transfer(
                    bought_combination,
                    sold_combination,
                )
