"""Ports: what the use cases need from the outside world."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Protocol

import pydantic

from lazyfpl.domain.models import POSITIONS, MatchStats

if TYPE_CHECKING:
    import numpy as np

    from lazyfpl.domain.ids import EntryId
    from lazyfpl.domain.models import CurrentTeam, Game
    from lazyfpl.domain.prediction import Predict

# Progress reporting: wraps an iterable, given a label and its length.
type Track[T] = Callable[[Iterable[T], str, int], Iterable[T]]


def untracked[T](items: Iterable[T], _desc: str, _total: int) -> Iterable[T]:
    return items


class Repository(Protocol):
    """The populated game snapshot plus the trained xP model."""

    def games(self) -> list[Game]: ...
    def prices(self) -> dict[int, int]: ...
    def replace(self, games: list[Game], prices: dict[int, int]) -> None:
        """Swap in a new snapshot. The stored model stays until save_model."""
        ...

    def load_model(self) -> bytes | None: ...
    def save_model(self, model: bytes) -> None: ...


class LiveGame(MatchStats):
    """A played game in the FPL API's element-summary history, in Game's names."""

    gw: int = pydantic.Field(alias="round")
    is_home: bool = pydantic.Field(alias="was_home")
    kickoff: dt.datetime = pydantic.Field(alias="kickoff_time")
    minutes: int
    opponent_team: int
    points: int = pydantic.Field(alias="total_points")
    selected: int


class HistoricGame(LiveGame):
    element: int
    gw: int = pydantic.Field(alias="GW")
    position: POSITIONS
    team: str


class Team(pydantic.BaseModel):
    code: int
    id: int
    name: str
    short_name: str


class UpcomingGame(pydantic.BaseModel):
    fixture: int | None = pydantic.Field(default=None, alias="id")
    gw: int | None = pydantic.Field(alias="event")
    kickoff_time: dt.datetime | None = pydantic.Field(default=None)
    team_a: int
    team_h: int
    finished: bool = False  # only the fixtures endpoint says


class Person(pydantic.BaseModel):
    """The element fields a Game copies; a historic player has no more."""

    code: int
    first_name: str
    id: int
    news: str
    second_name: str
    web_name: str


class Element(Person):
    element_type: int
    now_cost: int
    team: int


class Event(pydantic.BaseModel):
    id: int
    deadline_time: str


class ElementType(pydantic.BaseModel):
    id: int
    singular_name_short: str


class Bootstrap(pydantic.BaseModel):
    element_types: list[ElementType]
    elements: list[Element]
    events: list[Event]
    teams: list[Team]


class Summary(pydantic.BaseModel):
    fixtures: list[UpcomingGame]
    history: list[LiveGame]


class FplSource(Protocol):
    """Live FPL API plus vaastav's per-season history, validated."""

    def bootstrap(self) -> Bootstrap: ...
    def element_summary(self, element_id: int) -> Summary:
        """The element's "fixtures" (upcoming) and "history" (played this season)."""
        ...

    def fixtures(self) -> Sequence[UpcomingGame]:
        """This season's fixtures: id, event, team_h, team_a, started, finished, ..."""
        ...

    def historic_teams(self, session: str) -> Sequence[Team]: ...
    def historic_games(self, session: str) -> Sequence[HistoricGame]: ...
    def historic_players(self, session: str) -> Sequence[Person]: ...


class TeamSource(Protocol):
    """A manager's FPL squad."""

    def current_team(self, entry: EntryId) -> CurrentTeam: ...


class Regressor(Protocol):
    """One model pooled over every player: fitted on feature rows, saved as bytes."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> bytes: ...

    def predictor(self, model: bytes) -> Predict:
        """Raises ValueError if `model` is not a model this regressor wrote."""
        ...
