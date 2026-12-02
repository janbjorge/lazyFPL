"""Squad scoring and selection constraints."""

from __future__ import annotations

import collections
from typing import Generator, Sequence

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
    return (squad_xP(lineup) ** 2 + best_lineup_xP(lineup) ** 2) ** 0.5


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
    return (tcnt(lineup) ** 2 + sscore(lineup, n=n) ** 2) ** 0.5


def team_constraint(lineup: Sequence[Player], n: int) -> bool:
    """
    Checks if any team is over-represented in the lineup.

    Returns True if the maximum number of players from any
    single team in the lineup does not exceed 'n'.
    """
    return max(collections.Counter(p.team for p in lineup).values()) <= n


class Squad:
    def __init__(self, players: Sequence[Player]):
        self.players = players

    def price(self) -> int:
        return squad_price(self.players)

    def best_lineup(self) -> list[Player]:
        return best_lineup(self.players)

    def SxP(self) -> float:
        # Squad xP
        return squad_xP(self.players)

    def LxP(self) -> float:
        # Lineup xP
        return best_lineup_xP(self.players)

    def CxP(self) -> float:
        # Combined xP
        return overall_xP(self.players)

    def tscore(self) -> int:
        return tcnt(self.players)

    def sscore(self, n: int) -> int:
        # "sscore -> "schedule score"
        return sscore(self.players, n=n)

    def tsscore(self, n: int) -> float:
        return tsscore(self.players, n=n)

    def __iter__(self) -> Generator[Player, None, None]:
        yield from self.players

    def __len__(self) -> int:
        return len(self.players)
