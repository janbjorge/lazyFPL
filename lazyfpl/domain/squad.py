"""Squad scoring and selection constraints."""

from __future__ import annotations

import collections
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from lazyfpl.domain.models import Player

MAX_PER_TEAM = 3  # FPL's limit of players from one club
MIN_GKP, MIN_DEF, MIN_MID, MIN_FWD = 1, 3, 2, 1
LINEUP_SIZE = 11


def squad_price(lineup: Sequence[Player]) -> int:
    """Calculates and returns the total price of a football squad."""
    return sum(p.price for p in lineup)


def squad_xP(lineup: Sequence[Player]) -> float:
    """Calculates and returns the total expected points (xP) of a football squad."""
    return sum(p.xP or 0 for p in lineup)


def overall_xP(lineup: Sequence[Player]) -> float:
    """Calculates and returns the overall expected points (xP) for a lineup."""
    return math.hypot(squad_xP(lineup), best_lineup_xP(lineup))


def best_lineup(team: Sequence[Player]) -> list[Player]:
    """Determines the best lineup based on expected points,
    respecting position constraints.
    """
    team = sorted(team, key=lambda x: x.xP or 0, reverse=True)
    gkps = [p for p in team if p.position == "GKP"]
    defs = [p for p in team if p.position == "DEF"]
    mids = [p for p in team if p.position == "MID"]
    fwds = [p for p in team if p.position == "FWD"]
    best = gkps[:MIN_GKP] + defs[:MIN_DEF] + mids[:MIN_MID] + fwds[:MIN_FWD]
    remainder = sorted(
        defs[MIN_DEF:] + mids[MIN_MID:] + fwds[MIN_FWD:],
        key=lambda x: x.xP or 0,
        reverse=True,
    )
    return best + remainder[: (LINEUP_SIZE - len(best))]


def best_lineup_xP(lineup: Sequence[Player]) -> float:
    """Calculates and returns the expected points of the best possible lineup."""
    return squad_xP(best_lineup(lineup))


def sscore(lineup: Sequence[Player], n: int) -> int:
    """Calculates and returns the 'schedule score' based on players
    playing in the same match."""
    # "sscore -> "schedule score"
    # counts players in the lineup who plays in same match, over the first n
    # gameweeks. Ex. l'pool vs. man. city, and your team has Haaland and Salah as
    # the only players from the l'pool and city, the sscore is 2 since both play
    # the same match (assuming they start/play ofc.)
    upcoming = [(p.team_short, f) for p in lineup for f in p.fixtures if f.upcoming]
    first = min((f.gw for _, f in upcoming), default=0)
    matches = collections.defaultdict(list)
    for team, f in upcoming:
        if f.fixture is not None and f.gw < first + n:
            matches[f.fixture].append(team)
    return sum(len(ts) for ts in matches.values() if len(set(ts)) > 1)


def tcnt(lineup: Sequence[Player]) -> int:
    """Counts and returns the total number of team constraints in a lineup."""
    return sum(v - 1 for v in collections.Counter(p.team for p in lineup).values()) * 2


def tsscore(lineup: Sequence[Player], n: int) -> float:
    """Calculates and returns the total 'team schedule score' for a lineup."""
    return math.hypot(tcnt(lineup), sscore(lineup, n=n))


def team_constraint(lineup: Sequence[Player], n: int) -> bool:
    """
    Checks if any team is over-represented in the lineup.

    Returns True if the maximum number of players from any
    single team in the lineup does not exceed 'n'.
    """
    return max(collections.Counter(p.team for p in lineup).values()) <= n
