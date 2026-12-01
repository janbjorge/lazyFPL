"""Ports: what the use cases need from the outside world."""

from __future__ import annotations

from typing import Protocol, Sequence

from lazyfpl.domain.models import Game
from lazyfpl.domain.prediction import Predict, Window


class Repository(Protocol):
    """The populated game snapshot plus one trained model per player."""

    def games(self) -> list[Game]: ...
    def prices(self) -> dict[int, int]: ...
    def replace(self, games: list[Game], prices: dict[int, int]) -> None:
        """Swap in a new snapshot; drops every stored model."""
        ...

    def load_model(self, player_id: int) -> bytes | None: ...
    def save_model(self, player_id: int, model: bytes) -> None: ...


class FplSource(Protocol):
    """Live FPL API plus vaastav's per-season history (raw rows)."""

    def bootstrap(self) -> dict: ...
    def element_fixtures(self, element_id: int) -> list[dict]: ...
    def historic_teams(self, session: str) -> list[dict]: ...
    def historic_games(self, session: str) -> list[dict]: ...
    def picks(self) -> list[int]: ...


class Regressor(Protocol):
    """Trains a per-player network; serves predictions from its saved weights."""

    def fit(
        self,
        x: Sequence[Window],
        y: Sequence[float],
        *,
        epochs: int,
        lr: float,
        batch_size: int,
    ) -> bytes: ...

    def predictor(self, model: bytes) -> Predict:
        """Raises ValueError if `model` is not a model this regressor wrote."""
        ...
