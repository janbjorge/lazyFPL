from __future__ import annotations

import pytest

from lazyfpl.domain import squad as constraints
from lazyfpl.domain.ids import PlayerCode, PlayerId
from lazyfpl.domain.models import Player

# Sample Player instances for testing
player1 = Player(
    id=PlayerId(1),
    code=PlayerCode(1),
    fixtures=[],
    name="Player1",
    news="",
    position="GKP",
    price=100,
    selected=11,
    team="TeamA",
    team_short="TA",
    webname="Player1",
    xP=None,
)
player2 = Player(
    id=PlayerId(2),
    code=PlayerCode(2),
    fixtures=[],
    name="Player2",
    news="",
    position="DEF",
    price=100,
    selected=22,
    team="TeamA",
    team_short="TA",
    webname="Player2",
    xP=None,
)
player3 = Player(
    id=PlayerId(3),
    code=PlayerCode(3),
    fixtures=[],
    name="Player3",
    news="",
    position="MID",
    price=100,
    selected=33,
    team="TeamB",
    team_short="TB",
    webname="Player3",
    xP=None,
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
    xP=None,
)


@pytest.mark.parametrize(
    "lineup, n, expected",
    [
        ([player1, player2, player3], 2, True),
        ([player1, player1, player3], 1, False),
    ],
)
def test_team_constraint(
    lineup: list[Player],
    n: int,
    expected: bool,
) -> None:
    assert constraints.team_constraint(lineup, n) == expected
