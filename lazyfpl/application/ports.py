"""Ports: what the use cases need from the outside world."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np

    from lazyfpl.domain.ids import EntryId
    from lazyfpl.domain.models import CurrentTeam, Game
    from lazyfpl.domain.prediction import Predict

type Json = Mapping[str, Json] | Sequence[Json] | str | int | float | bool | None
type Row = Mapping[str, Json]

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


class FplSource(Protocol):
    """Live FPL API plus vaastav's per-season history (raw rows)."""

    def bootstrap(self) -> Row: ...
    def element_summary(self, element_id: int) -> Row:
        """The element's "fixtures" (upcoming) and "history" (played this season)."""
        ...

    def fixtures(self) -> Sequence[Row]:
        """This season's fixtures: id, event, team_h, team_a, started, finished, ..."""
        ...

    def historic_teams(self, session: str) -> Sequence[Row]: ...
    def historic_games(self, session: str) -> Sequence[Row]: ...
    def historic_players(self, session: str) -> Sequence[Row]: ...


class TeamSource(Protocol):
    """A manager's FPL squad."""

    def current_team(self, entry: EntryId) -> CurrentTeam: ...


class Regressor(Protocol):
    """One model pooled over every player: fitted on feature rows, saved as bytes."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> bytes: ...

    def predictor(self, model: bytes) -> Predict:
        """Raises ValueError if `model` is not a model this regressor wrote."""
        ...
