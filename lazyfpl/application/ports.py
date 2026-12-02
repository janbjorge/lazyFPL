"""Ports: what the use cases need from the outside world."""

from __future__ import annotations

from typing import Callable, Iterable, Protocol, TypeVar

import numpy as np

from lazyfpl.domain.ids import EntryId
from lazyfpl.domain.models import CurrentTeam, Game
from lazyfpl.domain.prediction import Predict

T = TypeVar("T")
# Progress reporting: wraps an iterable, given a label and its length.
Track = Callable[[Iterable[T], str, int], Iterable[T]]


def untracked(items: Iterable[T], desc: str, total: int) -> Iterable[T]:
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


class FplSource(Protocol):
    """Live FPL API plus vaastav's per-season history (raw rows)."""

    def bootstrap(self) -> dict: ...
    def element_summary(self, element_id: int) -> dict:
        """The element's "fixtures" (upcoming) and "history" (played this season)."""
        ...

    def fixtures(self) -> list[dict]:
        """This season's fixtures: id, event, team_h, team_a, started, finished, ..."""
        ...

    def historic_teams(self, session: str) -> list[dict]: ...
    def historic_games(self, session: str) -> list[dict]: ...
    def historic_players(self, session: str) -> list[dict]: ...


class TeamSource(Protocol):
    """A manager's FPL squad."""

    def current_team(self, entry: EntryId) -> CurrentTeam: ...


class Regressor(Protocol):
    """One model pooled over every player: fitted on feature rows, saved as bytes."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> bytes: ...

    def predictor(self, model: bytes) -> Predict:
        """Raises ValueError if `model` is not a model this regressor wrote."""
        ...
