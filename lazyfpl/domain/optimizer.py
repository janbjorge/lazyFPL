"""Squad search: the best 15-man squads within budget and team limits."""

from __future__ import annotations

import heapq
import itertools
from typing import Generator, NamedTuple, Protocol

from lazyfpl.domain.models import POSITIONS, Player
from lazyfpl.domain.squad import (
    Squad,
    overall_xP,
    squad_price,
    squad_xP,
    team_constraint,
)


class Progress(Protocol):
    def reset(self) -> object: ...
    def update(self, n: int) -> object: ...
    def set_postfix_str(self, s: str) -> object: ...


SQUAD_SHAPE: dict[POSITIONS, int] = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}


class PositionCombination(NamedTuple):
    price: int
    xP: float
    players: tuple[Player, ...]


def position_combinations(
    pool: list[Player],
    combinations: int,
) -> list[PositionCombination]:
    """Generates and returns sorted combinations of players with their
    total price and expected points."""
    assert combinations > 0
    return sorted(
        (
            PositionCombination(squad_price(c), squad_xP(c), c)
            for c in itertools.combinations(pool, combinations)
        ),
        key=lambda x: (x[1], -x[0]),
        reverse=True,
    )


def position_price_candidates(
    pool: list[Player],
    topn: int,
) -> Generator[Player, None, None]:
    """Iterates over players in a pool, returning the top
    players based on position and price."""
    for _, players in itertools.groupby(
        sorted(pool, key=lambda x: (x.position, x.price)),
        key=lambda x: (x.position, x.price),
    ):
        toadd = []
        team = set[str]()
        for player in sorted(players, key=lambda x: x.xP or 0, reverse=True):
            if player.team not in team:
                toadd.append(player)
                team.add(player.team)
        yield from toadd[:topn]


def must_include(
    combinations: list[PositionCombination],
    include: list[Player],
) -> list[PositionCombination]:
    """Filters combinations to only include certain players."""
    return (
        [c for c in combinations if all(i in c[-1] for i in include)]
        if include
        else combinations
    )


def lineups_xp(
    gkp_combinations: list[PositionCombination],
    def_combinations: list[PositionCombination],
    mid_combinations: list[PositionCombination],
    fwd_combinations: list[PositionCombination],
    budget_lower: int = 900,
    budget_upper: int = 1_000,
    n_squads: int = 1_000,
    max_players_per_team: int = 3,
    score_decay: float = 0.995,
    *,
    progress: Progress,
) -> list[Squad]:
    """Generates the best possible lineups within given constraints."""
    # All combinations sorted from higest -> lowest xP.
    assert 0 < score_decay < 1

    total = (
        len(gkp_combinations)
        * len(def_combinations)
        * len(mid_combinations)
        * len(fwd_combinations)
    )

    if not total:
        return []

    best_squads = list[tuple[tuple[float, float, int], tuple[Player, ...]]]()
    best_squad_xp = sum(
        (
            gkp_combinations[0][1],
            def_combinations[0][1],
            mid_combinations[0][1],
            fwd_combinations[0][1],
        )
    )

    max_mid_price = max(price for price, _, _ in mid_combinations)
    min_mid_price = min(price for price, _, _ in mid_combinations)
    max_mid_xp = max(xp for _, xp, _ in mid_combinations)

    max_def_price = max(price for price, _, _ in def_combinations)
    min_def_price = min(price for price, _, _ in def_combinations)
    max_def_xp = max(xp for _, xp, _ in def_combinations)

    sequence: int = 0

    while len(best_squads) < min(n_squads, total) and best_squad_xp > 0:
        best_squad_xp *= score_decay
        progress.reset()
        progress.set_postfix_str(f"Squad xP cutoff: {best_squad_xp:.1f}")
        for gp, gxp, g in gkp_combinations:
            for fp, fxp, f in fwd_combinations:
                progress.update(len(def_combinations) * len(mid_combinations))

                if gxp + fxp + max_def_xp + max_mid_xp < best_squad_xp:
                    # Could use break, but messes up tqdm.
                    continue

                if gp + fp + min_def_price + min_mid_price > budget_upper:
                    continue

                if gp + fp + max_def_price + max_mid_price < budget_lower:
                    continue

                if not team_constraint(g + f, max_players_per_team):
                    continue

                for dp, dxp, d in def_combinations:
                    if gxp + fxp + dxp + max_mid_xp < best_squad_xp:
                        break

                    if gp + fp + dp + min_mid_price > budget_upper:
                        continue

                    if gp + fp + dp + max_mid_price < budget_lower:
                        continue

                    if not team_constraint(g + f + d, max_players_per_team):
                        continue

                    for mp, mxp, m in mid_combinations:
                        if gxp + fxp + dxp + mxp < best_squad_xp:
                            break

                        if (
                            budget_lower <= (price := mp + dp + fp + gp) <= budget_upper
                            and team_constraint(
                                squad := g + f + d + m,
                                n=max_players_per_team,
                            )
                            and (oxp := overall_xP(squad)) > best_squad_xp
                            and not any(squad == s for _, s in best_squads)
                        ):
                            (
                                heapq.heappushpop
                                if len(best_squads) >= n_squads
                                else heapq.heappush
                            )(
                                best_squads,
                                (
                                    (
                                        round(oxp, 1),
                                        price,
                                        sequence := sequence + 1,
                                    ),
                                    squad,
                                ),
                            )

    return [Squad(heapq.heappop(best_squads)[-1]) for _ in range(len(best_squads))]


def squad_combinations(
    pool: list[Player],
    include: list[Player],
) -> dict[POSITIONS, list[PositionCombination]]:
    """Per position: every way to fill its squad slots that keeps `include`."""
    return {
        position: must_include(
            position_combinations(
                pool=[p for p in pool if p.position == position],
                combinations=n,
            ),
            [p for p in include if p.position == position],
        )
        for position, n in SQUAD_SHAPE.items()
    }
