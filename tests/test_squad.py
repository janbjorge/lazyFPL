import dataclasses

import pytest

from lazyfpl.domain import squad as helpers
from lazyfpl.domain.ids import PlayerCode, PlayerId
from lazyfpl.domain.models import Player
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
    "lineup, expected_price",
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
    "lineup, expected_xp",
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
    "lineup, expected_overall_xp",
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


def test_squad_methods_match_the_functions() -> None:
    squad = helpers.Squad(lineup)
    assert squad.CxP() == helpers.overall_xP(lineup)
    assert squad.LxP() == helpers.best_lineup_xP(lineup)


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
    assert helpers.Squad([arsenal, chelsea]).sscore(1) == 2
