from __future__ import annotations

from typing import Sequence

from lazyfpl.application import usecases
from lazyfpl.domain.models import Game
from lazyfpl.domain.prediction import Predict, Window
from tests.factories import game


class MemoryRepository:
    def __init__(self, games: list[Game]) -> None:
        self._games, self.models = games, dict[int, bytes]()

    def games(self) -> list[Game]:
        return self._games

    def prices(self) -> dict[int, int]:
        return {1: 100, 2: 50}

    def replace(self, games: list[Game], prices: dict[int, int]) -> None:
        raise NotImplementedError

    def load_model(self, player_id: int) -> bytes | None:
        return self.models.get(player_id)

    def save_model(self, player_id: int, model: bytes) -> None:
        self.models[player_id] = model


class ConstantRegressor:
    """Predicts the mean training target."""

    def fit(
        self,
        x: Sequence[Window],
        y: Sequence[float],
        *,
        epochs: int,
        lr: float,
        batch_size: int,
    ) -> bytes:
        return str(sum(y) / len(y)).encode()

    def predictor(self, model: bytes) -> Predict:
        return lambda windows: [float(model)] * len(windows)


def test_train_saves_models_and_reports_xp() -> None:
    games = [game(i) for i in range(8)] + [game(8 + i, upcoming=True) for i in range(3)]
    # Player 2 has only played: no upcoming game, so not a candidate at all.
    games += [
        game(i, player_id=2, player="Cole Palmer", team="Chelsea", opponent="Arsenal")
        for i in range(8)
    ]
    repo = MemoryRepository(games)

    players, featurize = usecases.load_players(repo)
    assert [p.id for p in players] == [1]
    assert players[0].price == 100

    (trained,) = usecases.train(
        players,
        repo,
        ConstantRegressor(),
        featurize,
        epochs=1,
        lr=0.1,
        upsample=1,
        batch_size=1,
        lookahead=2,
        backtrace=3,
    )
    assert trained is not None
    assert 1 in repo.models
    mean = float(repo.models[1])
    assert trained.xP == round(2 * mean, 1)


def test_players_without_model_get_no_xp() -> None:
    games = [game(i) for i in range(5)] + [game(5, upcoming=True)]
    repo = MemoryRepository(games)
    players, featurize = usecases.load_players(repo)
    (player,) = usecases.with_xp(players, repo, ConstantRegressor(), featurize, 3, 3)
    assert player.xP is None
