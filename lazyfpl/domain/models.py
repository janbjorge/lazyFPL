"""Entities: games, players and summary statistics. Pure; no I/O."""

from __future__ import annotations

import dataclasses
import datetime
import statistics
from typing import Iterable, Literal, get_args

import pydantic

from lazyfpl.domain.ids import EntryId, PlayerCode, PlayerId, Price

SESSIONS = Literal["2021-22", "2022-23", "2023-24", "2024-25"]
CURRENT_SESSION: SESSIONS = get_args(SESSIONS)[-1]
POSITIONS = Literal["GKP", "DEF", "MID", "FWD"]


def position_order(position: POSITIONS) -> int:
    return get_args(POSITIONS).index(position)


@dataclasses.dataclass
class Summary:
    min: float
    max: float
    mean: float
    std: float
    variance: float

    @staticmethod
    def fromiter(values: Iterable[float]) -> Summary:
        """Creates a Summary from an iterable of float values."""
        values = list(values)
        return Summary(
            min=min(values),
            max=max(values),
            mean=(mean := statistics.mean(values)),
            std=statistics.stdev(values, mean),
            variance=statistics.variance(values, mean),
        )

    def unit_variance_normalization(self, value: float) -> float:
        return (value - self.mean) / self.variance


class Game(pydantic.BaseModel):
    gw: int
    is_home: bool
    kickoff: datetime.datetime
    minutes: int | None
    news: str
    opponent: str
    opponent_short: str
    opponent_strength: int
    player_id: PlayerId
    player_code: PlayerCode
    player: str
    points: int | None
    position: POSITIONS
    selected: int
    session: SESSIONS
    team: str
    team_short: str
    team_strength: int
    upcoming: bool
    webname: str


@dataclasses.dataclass(eq=True, unsafe_hash=True)
class Player:
    # Equal by id only: names repeat (two Ben Davies in 2021-22), ids do not.
    id: PlayerId = dataclasses.field(compare=True)
    code: PlayerCode = dataclasses.field(compare=False)
    fixtures: list[Game] = dataclasses.field(compare=False, repr=False)
    name: str = dataclasses.field(compare=False)
    news: str = dataclasses.field(compare=False)
    position: POSITIONS = dataclasses.field(compare=False)
    price: int = dataclasses.field(compare=False)
    selected: int = dataclasses.field(compare=False)
    team: str = dataclasses.field(compare=False)
    team_short: str = dataclasses.field(compare=False)
    webname: str = dataclasses.field(compare=False)
    xP: float | None = dataclasses.field(compare=False)

    def tp(self, session: SESSIONS = CURRENT_SESSION) -> int:
        return sum(f.points or 0 for f in self.fixtures if f.session == session)

    def mtm(self, last: int) -> float:
        """Mean minutes over the last `last` played games."""
        played = sorted(
            (f for f in self.fixtures if not f.upcoming),
            key=lambda x: x.kickoff,
        )
        try:
            # minutes is None until the gameweek has started.
            return statistics.mean(f.minutes or 0 for f in played[-last:])
        except statistics.StatisticsError:
            return 0.0

    def upcoming_difficulty(self, n: int) -> int:
        upcoming = sorted(
            (f for f in self.fixtures if f.upcoming), key=lambda x: x.kickoff
        )
        return sum(f.team_strength - f.opponent_strength for f in upcoming[:n])

    def upcoming_opponents(self) -> list[str]:
        return [
            x.opponent_short
            for x in sorted(
                (f for f in self.fixtures if f.upcoming),
                key=lambda f: f.kickoff,
            )
        ]


@dataclasses.dataclass(frozen=True, slots=True)
class Pick:
    player: PlayerId
    selling_price: Price | None  # None: the source does not know it


@dataclasses.dataclass(frozen=True, slots=True)
class CurrentTeam:
    """A manager's squad, as far as one source can see it."""

    entry: EntryId
    picks: tuple[Pick, ...]
    bank: Price
    free_transfers: int | None  # None: the source does not know it
    pending_included: bool  # False: the squad at the last deadline, not later transfers
