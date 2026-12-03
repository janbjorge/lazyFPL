from __future__ import annotations

import dataclasses
from typing import override

import numpy as np
import pytest

from lazyfpl.application import usecases
from lazyfpl.domain.ids import PlayerId, Price
from lazyfpl.domain.models import POSITIONS, CurrentTeam, Game, Pick, Player
from lazyfpl.domain.prediction import BackEval, Predict
from tests.factories import KICKOFF, game, league, player

NOW = KICKOFF  # factory upcoming games have no deadline: always open


class MemoryRepository:
    def __init__(self, games: list[Game]) -> None:
        self._games = games
        self.model: bytes | None = None

    def games(self) -> list[Game]:
        return self._games

    def prices(self) -> dict[int, int]:
        return {g.player_id: 50 for g in self._games}

    def replace(self, games: list[Game], prices: dict[int, int]) -> None:
        raise NotImplementedError

    def load_model(self) -> bytes | None:
        return self.model

    def save_model(self, model: bytes) -> None:
        self.model = model


class ConstantRegressor:
    """Predicts the mean training target."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> bytes:
        return str(float(y.mean())).encode()

    def predictor(self, model: bytes) -> Predict:
        value = float(model)
        return lambda x: np.full(len(x), value)


class CorruptRegressor(ConstantRegressor):
    @override
    def predictor(self, model: bytes) -> Predict:
        msg = "Not a ridge model; run `fpl update`."
        raise ValueError(msg)


def test_trained_model_gives_xp_over_the_lookahead() -> None:
    # gw 7, a blank gw 8, a double gw 9, gw 10
    repo = MemoryRepository(league(6, upcoming=(1, 0, 2, 1)))
    players, features = usecases.load_players(repo, NOW)

    check = usecases.train(repo, ConstantRegressor(), gameweeks=2)
    assert isinstance(check, BackEval)
    assert repo.model is not None

    rated = usecases.with_xp(players, features, repo, ConstantRegressor(), 3)
    assert len(rated) == 12
    assert {p.xP for p in rated} == {round(3 * float(repo.model), 1)}


@pytest.mark.parametrize(
    ("model", "regressor"),
    [(None, ConstantRegressor()), (b"2.0", CorruptRegressor())],
)
def test_without_a_usable_model_xp_is_none(
    model: bytes | None,
    regressor: ConstantRegressor,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = MemoryRepository(league(3, upcoming=(1,)))
    repo.model = model
    players, features = usecases.load_players(repo, NOW)
    rated = usecases.with_xp(players, features, repo, regressor, 3)
    assert [p.xP for p in rated] == [None] * 12
    (record,) = [r for r in caplog.records if r.levelname == "WARNING"]
    assert "fpl update" in record.getMessage()


def test_candidates_have_a_played_and_an_upcoming_game() -> None:
    games = league(3, upcoming=(1,))
    live = games[0]
    mine = [g for g in games if g.player_code == live.player_code]
    # A departed player kept an element id a live player has now; a new signing
    # has not played.
    departed = [g.model_copy(update={"player_code": 1}) for g in mine[:-1]]
    signing = [mine[-1].model_copy(update={"player_code": 2, "player_id": 99})]

    players, _ = usecases.load_players(
        MemoryRepository(games + departed + signing), NOW
    )

    assert sorted(p.code for p in players) == sorted({g.player_code for g in games})
    (kept,) = [p for p in players if p.id == live.player_id]
    assert kept.fixtures == mine
    assert kept.price == 50


def test_a_locked_gameweek_is_no_longer_upcoming() -> None:
    games = league(3, upcoming=(1, 1))
    deadline = min(g.kickoff for g in games if g.gw == 4)
    games = [
        g.model_copy(update={"deadline": deadline}) if g.gw == 4 else g for g in games
    ]
    players, _ = usecases.load_players(MemoryRepository(games), deadline)
    assert {g.gw for p in players for g in p.fixtures if g.upcoming} == {5}


def test_a_never_played_player_with_only_locked_games_is_skipped() -> None:
    games = league(3, upcoming=(1, 1))
    deadline = min(g.kickoff for g in games if g.gw == 4)
    games = [
        g.model_copy(update={"deadline": deadline}) if g.gw == 4 else g for g in games
    ]
    rookie = game(3, upcoming=True, deadline=deadline, player_id=99, player_code=999)
    players, _ = usecases.load_players(MemoryRepository([*games, rookie]), deadline)
    assert players
    assert 99 not in {p.id for p in players}


def test_train_checks_the_last_finished_gameweeks() -> None:
    repo = MemoryRepository(league(6, upcoming=(1,)))
    result = usecases.train(repo, ConstantRegressor(), gameweeks=2)
    assert isinstance(result, BackEval)
    assert result.gameweeks == [("2024-25", 5), ("2024-25", 6)]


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
    squad = [out]
    assert usecases.best_transfers(squad, [into], [], 1, Price(9), 1) == []
    (best,) = usecases.best_transfers(squad, [into], [], 1, Price(10), 1)
    assert best.bought.players == (into,)


@pytest.mark.parametrize(("free", "last_sold"), [(1, 1), (2, 2), (None, 2)])
def test_transfers_are_ranked_after_the_hit_for_extra_transfers(
    free: int | None, last_sold: int
) -> None:
    base = dataclasses.replace(player(3, 1), price=50, xP=1.0)

    def make(i: int, position: POSITIONS, xP: float) -> Player:
        return dataclasses.replace(
            base,
            id=PlayerId(i),
            webname=f"P{i}",
            name=f"P{i}",
            position=position,
            xP=xP,
        )

    squad = [make(1, "DEF", 1.0), make(2, "MID", 1.0)]
    pool = [make(3, "DEF", 3.5), make(4, "MID", 1.5)]  # gains 2.5 and 0.5
    best = usecases.best_transfers(squad, pool, [], 2, Price(100), free)[-1]
    assert len(best.sold.players) == last_sold


def test_transfers_never_buy_a_player_already_owned() -> None:
    # The squad holds the selling price; the pool holds the market price and a new xP.
    owned = dataclasses.replace(player(3, 1), price=50, xP=1.0)
    market = dataclasses.replace(owned, price=55, xP=2.0)
    other = dataclasses.replace(owned, id=PlayerId(2), xP=1.5)
    transfers = usecases.best_transfers([owned], [market, other], [], 1, Price(100), 1)
    assert [p.id for t in transfers for p in t.bought.players] == [2]


def test_include_takes_players_not_teams() -> None:
    saka = player(0, 1)
    odegaard = dataclasses.replace(
        saka, id=PlayerId(2), name="Martin Odegaard", webname="Odegaard"
    )
    with pytest.raises(ValueError, match="Arsenal"):
        usecases.lineup_pool([saka, odegaard], ["Arsenal"], [], 3, 3)


def _palmers() -> list[Player]:
    """Chelsea's midfielder and a goalkeeper, both webnamed Palmer."""
    mid = dataclasses.replace(
        player(3, 1),
        id=PlayerId(2),
        name="Cole Palmer",
        webname="Palmer",
        team="Chelsea",
    )
    gkp = dataclasses.replace(
        mid, id=PlayerId(3), name="Jim Palmer", position="GKP", team="Everton"
    )
    return [player(3, 1), mid, gkp]


def test_a_name_that_matches_nothing_is_an_error() -> None:
    saka = player(3, 1)
    with pytest.raises(ValueError, match="--include 'Sakaa'"):
        usecases.lineup_pool([saka], ["Sakaa"], [], 3, 3)
    with pytest.raises(ValueError, match="--add 'Sakaa'"):
        usecases.transfer_pool([saka], ["Sakaa"], [], 3, 3)
    with pytest.raises(ValueError, match="--exclude 'Arsenl'"):
        usecases.lineup_pool([saka], [], ["Arsenl"], 3, 3)
    with pytest.raises(ValueError, match="--exclude 'Arsenl'"):
        usecases.transfer_pool([saka], [], ["Arsenl"], 3, 3)


def test_an_ambiguous_name_lists_the_matches_and_the_full_name_picks_one() -> None:
    players = _palmers()
    for call in (usecases.lineup_pool, usecases.transfer_pool):
        with pytest.raises(ValueError, match=r"Cole Palmer, Chelsea, MID.*full name"):
            call(players, ["Palmer"], [], 3, 3)
    _, included = usecases.lineup_pool(players, ["Cole Palmer"], [], 3, 3)
    assert [p.name for p in included] == ["Cole Palmer"]
    assert [
        p.name for p in usecases.transfer_pool(players, ["Cole Palmer"], [], 3, 3)
    ] == ["Cole Palmer"]


def test_exclude_takes_a_team_name_for_all_its_players() -> None:
    saka = dataclasses.replace(player(5, 1), xP=7.0)
    palmer = dataclasses.replace(
        saka, id=PlayerId(2), name="Cole Palmer", webname="Palmer", team="Chelsea"
    )
    chelsea = dataclasses.replace(palmer, id=PlayerId(3), webname="Other")
    assert usecases.transfer_pool([saka, palmer, chelsea], [], ["Chelsea"], 3, 3) == [
        saka
    ]


def test_add_takes_a_full_name() -> None:
    saka = player(3, 1)  # no xP: only an added player is in the pool
    assert usecases.transfer_pool([saka], ["bukayo saka"], [], 3, 3) == [saka]


def test_adding_a_player_already_in_the_team_is_an_error() -> None:
    owned = dataclasses.replace(player(3, 1), price=50, xP=1.0)
    market = dataclasses.replace(owned, price=55)
    with pytest.raises(ValueError, match="Bukayo Saka is already in your team"):
        usecases.best_transfers([owned], [market], ["Saka"], 1, Price(100), 1)


def test_name_filters_ignore_case() -> None:
    saka = dataclasses.replace(player(5, 1), xP=7.0)
    assert usecases.transfer_pool([saka], [], ["arsenal"], 3, 3) == []
    assert usecases.lineup_pool([saka], ["saka"], [], 3, 3)[1] == [saka]


def test_the_xp_floor_scales_with_the_lookahead() -> None:
    saka = dataclasses.replace(player(5, 3), xP=5.0)  # 2.0 per gameweek
    assert usecases.transfer_pool([saka], [], [], 3, 2) == [saka]
    assert usecases.transfer_pool([saka], [], [], 3, 3) == []


def test_a_player_on_the_floors_is_a_candidate_everywhere() -> None:
    lookahead = 3
    saka = player(3, 3)
    saka = dataclasses.replace(
        saka,
        fixtures=[
            f if f.upcoming else f.model_copy(update={"minutes": 60})
            for f in saka.fixtures
        ],
        selected=usecases.MIN_SELECTED + 1,
        xP=usecases.MIN_XP_PER_GW * lookahead,
    )
    assert saka.mtm(3) == usecases.MIN_MTM
    assert usecases.differentials(
        [saka], None, no_news=False, backtrace=3, lookahead=lookahead
    ) == [saka]
    assert saka in usecases.lineup_pool([saka], [], [], 3, lookahead)[0]
    assert usecases.transfer_pool([saka], [], [], 3, lookahead) == [saka]


def test_the_xp_floor_follows_the_gameweeks_left() -> None:
    saka = player(3, 1)  # one open gameweek, lookahead 3
    saka = dataclasses.replace(
        saka,
        fixtures=[
            f if f.upcoming else f.model_copy(update={"minutes": 60})
            for f in saka.fixtures
        ],
        selected=usecases.MIN_SELECTED + 1,
        xP=usecases.MIN_XP_PER_GW,
    )
    assert usecases.differentials(
        [saka], None, no_news=False, backtrace=3, lookahead=3
    ) == [saka]
    assert saka in usecases.lineup_pool([saka], [], [], 3, 3)[0]
    assert usecases.transfer_pool([saka], [], [], 3, 3) == [saka]


def test_a_blank_does_not_shrink_the_gameweeks_xp_covers() -> None:
    both = dataclasses.replace(player(3, 2), xP=3.0)
    blank = dataclasses.replace(
        both,
        id=PlayerId(2),
        webname="Blank",
        name="Blank",
        fixtures=[f for f in both.fixtures if f.gw != 4],  # no game in gw 4
    )
    # Two gameweeks open for the league, so the floor is 4.0 for him too.
    assert usecases.transfer_pool([both, blank], [], [], 3, 2) == []
    assert usecases.transfer_pool([blank], [], [], 3, 2) == [blank]


def test_the_squad_search_takes_the_best_per_position_and_the_included() -> None:
    mids = [
        dataclasses.replace(
            player(5, 1), id=PlayerId(i), webname=f"M{i}", name=f"M{i}", xP=10.0 + i
        )
        for i in range(4)
    ]
    pool, included = usecases.lineup_pool(mids, ["M0"], [], 3, 3, {"MID": 2})
    assert sorted(p.webname for p in pool) == ["M0", "M2", "M3"]
    assert [p.webname for p in included] == ["M0"]
