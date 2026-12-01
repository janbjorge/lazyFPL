from __future__ import annotations

import dataclasses
from typing import Sequence

import pytest

from lazyfpl.application import usecases
from lazyfpl.domain.ids import PlayerId, Price
from lazyfpl.domain.models import CurrentTeam, Game, Pick
from lazyfpl.domain.prediction import Predict, Window
from lazyfpl.domain.squad import Squad
from tests.factories import game, player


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


def test_trained_models_give_xp() -> None:
    games = [game(i) for i in range(8)] + [game(8 + i, upcoming=True) for i in range(3)]
    # Player 2 has only played: no upcoming game, so not a candidate at all.
    games += [
        game(i, player_id=2, player="Cole Palmer", team="Chelsea", opponent="Arsenal")
        for i in range(8)
    ]
    repo = MemoryRepository(games)

    players, featurize = usecases.load_players(repo)
    assert [(p.id, p.code) for p in players] == [(1, 223340)]
    assert players[0].price == 100

    usecases.train(players, repo, ConstantRegressor(), featurize, backtrace=3)
    assert set(repo.models) == {1}

    (player,) = usecases.with_xp(players, repo, ConstantRegressor(), featurize, 2, 3)
    assert player.xP == round(2 * float(repo.models[1]), 1)


def test_players_without_model_get_no_xp() -> None:
    games = [game(i) for i in range(5)] + [game(5, upcoming=True)]
    repo = MemoryRepository(games)
    players, featurize = usecases.load_players(repo)
    (player,) = usecases.with_xp(players, repo, ConstantRegressor(), featurize, 3, 3)
    assert player.xP is None


def test_my_team_prices_players_at_their_selling_price() -> None:
    saka = player(3, 1)
    palmer = dataclasses.replace(
        saka, id=PlayerId(2), name="Cole Palmer", webname="Palmer"
    )
    benched = dataclasses.replace(saka, id=PlayerId(3), name="Other", webname="Other")
    team = CurrentTeam(
        picks=(Pick(PlayerId(1), Price(95)), Pick(PlayerId(2), None)),
        bank=Price(0),
        free_transfers=1,
        pending_included=True,
    )
    squad = usecases.my_team(team, [saka, palmer, benched])
    assert [(p.id, p.price) for p in squad] == [(1, 95), (2, 100)]


def test_my_team_warns_about_picks_missing_from_the_data(
    caplog: pytest.LogCaptureFixture,
) -> None:
    team = CurrentTeam(
        picks=(Pick(PlayerId(1), None), Pick(PlayerId(7), None)),
        bank=Price(0),
        free_transfers=1,
        pending_included=True,
    )
    usecases.my_team(team, [player(3, 1)])
    (record,) = [r for r in caplog.records if r.levelname == "WARNING"]
    assert "7" in record.getMessage()


def test_transfers_cost_at_most_the_bank_plus_what_selling_raises() -> None:
    out = dataclasses.replace(player(3, 1), price=50, xP=1.0)
    into = dataclasses.replace(
        out, id=PlayerId(2), name="Cole Palmer", webname="Palmer", price=60, xP=5.0
    )
    squad = Squad([out])
    assert usecases.best_transfers(squad, [into], [], 1, Price(9)) == []
    (best,) = usecases.best_transfers(squad, [into], [], 1, Price(10))
    assert best.bought.players == (into,)


def test_transfers_never_buy_a_player_already_owned() -> None:
    # The squad holds the selling price; the pool holds the market price and a new xP.
    owned = dataclasses.replace(player(3, 1), price=50, xP=1.0)
    market = dataclasses.replace(owned, price=55, xP=2.0)
    other = dataclasses.replace(owned, id=PlayerId(2), xP=1.5)
    transfers = usecases.best_transfers(
        Squad([owned]), [market, other], [], 1, Price(100)
    )
    assert [p.id for t in transfers for p in t.bought.players] == [2]


def test_include_takes_players_not_teams() -> None:
    saka = player(0, 1)
    odegaard = dataclasses.replace(
        saka, id=PlayerId(2), name="Martin Odegaard", webname="Odegaard"
    )
    _, included = usecases.lineup_pool([saka, odegaard], ["Arsenal"], [], 3)
    assert included == []


def test_name_filters_ignore_case() -> None:
    saka = dataclasses.replace(player(5, 1), xP=7.0)
    assert usecases.transfer_pool([saka], [], ["arsenal"], 3) == []
    assert usecases.lineup_pool([saka], ["saka"], [], 3)[1] == [saka]
