"""Transfer search: swaps of up to n players that raise squad xP."""

from __future__ import annotations

import collections
import itertools
from typing import Callable, Generator, NamedTuple, Sequence

from lazyfpl.domain.models import Player
from lazyfpl.domain.optimizer import PositionCombination
from lazyfpl.domain.squad import squad_price, squad_xP


class Transfer(NamedTuple):
    bought: PositionCombination
    sold: PositionCombination


def transfer(
    current: Sequence[Player],
    pool: Sequence[Player],
    add: Sequence[Player],
    remove: Sequence[Player],
    max_transfers: int,
    max_budget: int = 1000,
    max_players_per_team: int = 3,
    log: Callable[[str], object] = lambda _: None,
) -> Generator[Transfer, None, None]:
    """Generates transfer options for a given squad within specified
    constraints and preferences."""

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

    if remove:
        for n, combinations in sold.items():
            sold[n] = tuple(
                c for c in combinations if all(r in c.players for r in remove)
            )

    pool = [p for p in pool if p not in current]
    bought = {
        n: tuple(
            PositionCombination(squad_price(c), squad_xP(c), c)
            for c in sorted(
                itertools.combinations(pool, n),
                key=squad_price,
            )
        )
        for n in range(1, max_transfers + 1)
    }
    if add:
        for n, combinations in bought.items():
            bought[n] = tuple(
                c for c in combinations if all(a in c.players for a in add)
            )

    min_bought_price = {
        n: min(c.price for c in combinations) for n, combinations in bought.items()
    }

    for n, combinations in sold.items():
        log(f"Sell combinations:   {n} - {len(combinations)}")

    for n, combinations in bought.items():
        log(f"Bought combinations: {n} - {len(combinations)}")

    current_squad_price = squad_price(current)
    current_team_tally = collections.Counter(p.team for p in current)

    for nin, bought_combinations in bought.items():
        for sold_combination in sold[nin]:
            if (
                current_squad_price - sold_combination.price + min_bought_price[nin]
                > max_budget
            ):
                continue

            for bought_combination in bought_combinations:
                if bought_combination.xP < sold_combination.xP:
                    continue

                if (
                    current_squad_price
                    - sold_combination.price
                    + bought_combination.price
                    > max_budget
                ):
                    continue

                team_tally = (
                    current_team_tally
                    + collections.Counter(p.team for p in bought_combination.players)
                    - collections.Counter(p.team for p in sold_combination.players)
                )
                if max(team_tally.values()) > max_players_per_team:
                    continue

                bought_sold_position_tally = collections.Counter(
                    p.position for p in bought_combination.players
                ) - collections.Counter(p.position for p in sold_combination.players)

                if bought_sold_position_tally:
                    continue

                yield Transfer(
                    bought_combination,
                    sold_combination,
                )
