import dataclasses
import datetime as dt

import pytest

from lazyfpl.domain import squad as helpers
from lazyfpl.domain.ids import PlayerCode, PlayerId
from lazyfpl.domain.models import Game, Player
from tests.factories import game, player

# Sample Player instances for testing with necessary attributes
player1 = Player(
    id=PlayerId(1),
    code=PlayerCode(1),
    fixtures=[],
    name="Player1",
    news="",
    position="GKP",
    price=25,
    selected=11,
    team="TeamA",
    team_short="TA",
    webname="Player1",
    xP=1.0,
)
player2 = Player(
    id=PlayerId(2),
    code=PlayerCode(2),
    fixtures=[],
    name="Player2",
    news="",
    position="DEF",
    price=50,
    selected=22,
    team="TeamA",
    team_short="TA",
    webname="Player2",
    xP=2.0,
)
player3 = Player(
    id=PlayerId(3),
    code=PlayerCode(3),
    fixtures=[],
    name="Player3",
    news="",
    position="MID",
    price=75,
    selected=33,
    team="TeamB",
    team_short="TB",
    webname="Player3",
    xP=3.0,
)
player4 = Player(
    id=PlayerId(4),
    code=PlayerCode(4),
    fixtures=[],
    name="Player4",
    news="",
    position="FWD",
    price=100,
    selected=44,
    team="TeamC",
    team_short="TC",
    webname="Player4",
    xP=4.0,
)
lineup = [player1, player2, player3, player4]


@pytest.mark.parametrize(
    ("lineup", "expected_price"),
    [
        (lineup, 250),
        ([], 0),
    ],
)
def test_squad_price(
    lineup: list[Player],
    expected_price: int,
) -> None:
    assert helpers.squad_price(lineup) == expected_price


@pytest.mark.parametrize(
    ("lineup", "expected_xp"),
    [
        (lineup, 10.0),
        ([], 0.0),
    ],
)
def test_squad_xP(
    lineup: list[Player],
    expected_xp: float,
) -> None:
    assert helpers.squad_xP(lineup) == expected_xp


@pytest.mark.parametrize(
    ("lineup", "expected_overall_xp"),
    [
        (lineup, pytest.approx(14.1421, 0.0001)),
        ([], 0.0),
    ],
)
def test_overall_xP(
    lineup: list[Player],
    expected_overall_xp: float,
) -> None:
    assert pytest.approx(helpers.overall_xP(lineup)) == expected_overall_xp


@pytest.mark.parametrize(
    ("lineup", "n", "expected"),
    [
        ([player1, player2, player3], 2, True),
        ([player1, player1, player3], 1, False),
    ],
)
def test_team_constraint(lineup: list[Player], n: int, expected: bool) -> None:
    assert helpers.team_constraint(lineup, n) == expected


def test_namesakes_are_different_players() -> None:
    namesake = dataclasses.replace(player1, id=PlayerId(99))
    assert namesake != player1
    assert len({player1, namesake}) == 2


def test_sscore_counts_players_in_the_same_match() -> None:
    arsenal = player(played=0, upcoming=1)
    chelsea = dataclasses.replace(
        arsenal,
        id=PlayerId(2),
        team="Chelsea",
        team_short="CHE",
        fixtures=[
            game(
                0,
                upcoming=True,
                team="Chelsea",
                team_short="CHE",
                opponent="Arsenal",
                opponent_short="ARS",
            )
        ],
    )
    assert helpers.sscore([arsenal, chelsea], n=1) == 2


def _chelsea(*games: Game, id: int = 2, team: str = "Chelsea") -> Player:
    return dataclasses.replace(
        player(played=0, upcoming=0),
        id=PlayerId(id),
        team=team,
        team_short=team[:3].upper(),
        fixtures=list(games),
    )


def _up(fixture: int, gw: int, team: str, opp: str, **kw: object) -> Game:
    return game(
        gw - 1,
        upcoming=True,
        fixture=fixture,
        team_short=team,
        opponent_short=opp,
        **kw,
    )


def test_sscore_meets_in_the_same_match_despite_a_double_gameweek() -> None:
    liv = _chelsea(
        _up(1, 1, "LIV", "EVE"),
        _up(2, 1, "LIV", "MCI"),
        _up(3, 2, "LIV", "ARS"),
        id=1,
        team="Liverpool",
    )
    mci = _chelsea(_up(2, 1, "MCI", "LIV"), _up(4, 2, "MCI", "CHE"), team="Man City")
    assert helpers.sscore([liv, mci], n=1) == 2


def test_sscore_counts_every_player_of_a_match_with_both_clubs() -> None:
    def club(i: int, team: str, opp: str) -> Player:
        return _chelsea(_up(1, 1, team, opp), id=i, team=team)

    assert (
        helpers.sscore(
            [
                club(1, "Liverpool", "MCI"),
                club(2, "Liverpool", "MCI"),
                club(3, "Man City", "LIV"),
            ],
            n=1,
        )
        == 3
    )
    assert (
        helpers.sscore([club(1, "Liverpool", "MCI"), club(2, "Liverpool", "MCI")], n=1)
        == 0
    )


def test_upcoming_opponents_cover_whole_gameweeks() -> None:
    p = _chelsea(
        _up(1, 1, "LIV", "EVE"),
        _up(2, 1, "LIV", "MCI", kickoff=game(0).kickoff + dt.timedelta(days=3)),
        _up(3, 2, "LIV", "ARS"),
        _up(4, 3, "LIV", "CHE"),
        _up(5, 4, "LIV", "TOT"),
    )
    assert p.upcoming_opponents(3) == ["EVE", "MCI", "ARS", "CHE"]
