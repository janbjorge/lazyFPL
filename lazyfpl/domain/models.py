"""Entities: games and players. Pure; no I/O."""

from __future__ import annotations

import dataclasses
import datetime as dt
import statistics
from typing import TYPE_CHECKING, Literal, get_args

import pydantic

from lazyfpl.domain.ids import PlayerCode, PlayerId

if TYPE_CHECKING:
    from lazyfpl.domain.ids import Price

SESSIONS = Literal[
    "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"
]
CURRENT_SESSION = pydantic.TypeAdapter(SESSIONS).validate_python(get_args(SESSIONS)[-1])
POSITIONS = Literal["GKP", "DEF", "MID", "FWD"]


def position_order(position: POSITIONS) -> int:
    return get_args(POSITIONS).index(position)


class MatchStats(pydantic.BaseModel):
    # The xP model's inputs: set on played games, None when the source lacks them.
    fixture: int | None = None
    goals_scored: int | None = None
    assists: int | None = None
    clean_sheets: int | None = None
    goals_conceded: int | None = None
    saves: int | None = None
    bonus: int | None = None
    starts: int | None = None
    expected_goals: float | None = None
    expected_assists: float | None = None
    defensive_contribution: int | None = None
    value: int | None = None
    team_h_score: int | None = None
    team_a_score: int | None = None


class Game(MatchStats):
    gw: int
    is_home: bool
    kickoff: dt.datetime
    minutes: int | None
    news: str
    opponent: str
    opponent_code: int  # teams join on code across seasons, as players do
    opponent_short: str
    # The live element id. A player no longer in the game keeps that season's id,
    # which can clash with a live one: group by player_code, not by this.
    player_id: PlayerId
    player_code: PlayerCode
    player: str
    points: int | None
    position: POSITIONS
    selected: int
    session: SESSIONS
    team: str
    team_code: int
    team_short: str
    upcoming: bool
    webname: str
    deadline: dt.datetime | None = None  # upcoming: its gameweek's deadline
    chance: float = 1.0  # upcoming: FPL's chance he plays the next gameweek, 0 to 1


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
    # xP is the team-then-share estimate: he is outside the model's population.
    estimated: bool = dataclasses.field(default=False, compare=False)
    # xP per gameweek of the lookahead, the next first; () while xP is None.
    xP_gw: tuple[float, ...] = dataclasses.field(default=(), compare=False)
    # FPL's chance, 0 to 1, that he plays the next gameweek; with_xp scales xP by it
    chance: float = dataclasses.field(default=1.0, compare=False)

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

    def upcoming_opponents(self, gameweeks: int) -> list[str]:
        """Opponents of the upcoming games in the next `gameweeks` gameweeks."""
        upcoming = [f for f in self.fixtures if f.upcoming]
        first = min((f.gw for f in upcoming), default=0)
        return [
            f.opponent_short
            for f in sorted(upcoming, key=lambda f: f.kickoff)
            if f.gw < first + gameweeks
        ]


@dataclasses.dataclass(frozen=True, slots=True)
class Pick:
    player: PlayerId
    selling_price: Price


@dataclasses.dataclass(frozen=True, slots=True)
class CurrentTeam:
    """A manager's squad, as far as one source can see it."""

    picks: tuple[Pick, ...]
    bank: Price
    free_transfers: int | None  # None: the game sets no limit
