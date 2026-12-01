from __future__ import annotations

import datetime

from lazyfpl.domain.ids import PlayerCode, PlayerId
from lazyfpl.domain.models import Game, Player

KICKOFF = datetime.datetime(2024, 8, 17, 15, tzinfo=datetime.timezone.utc)


def game(n: int, **overrides: object) -> Game:
    """The n-th weekly game of player 1 (Arsenal, at home vs Chelsea)."""
    fields: dict[str, object] = {
        "gw": n + 1,
        "is_home": True,
        "kickoff": KICKOFF + datetime.timedelta(weeks=n),
        "minutes": 45 + (n % 2) * 45,
        "news": "",
        "opponent": "Chelsea",
        "opponent_short": "CHE",
        "opponent_strength": 4,
        "player_id": 1,
        "player_code": 223340,
        "player": "Bukayo Saka",
        "points": n % 5,
        "position": "MID",
        "selected": 1000,
        "session": "2024-25",
        "team": "Arsenal",
        "team_short": "ARS",
        "team_strength": 4,
        "upcoming": False,
        "webname": "Saka",
    }
    if overrides.get("upcoming"):
        fields |= {"minutes": None, "points": None, "selected": -1}
    return Game.model_validate(fields | overrides)


def player(played: int, upcoming: int) -> Player:
    fixtures = [game(i) for i in range(played)] + [
        game(played + i, upcoming=True) for i in range(upcoming)
    ]
    return Player(
        id=PlayerId(1),
        code=PlayerCode(223340),
        fixtures=fixtures,
        name="Bukayo Saka",
        news="",
        position="MID",
        price=100,
        selected=1000,
        team="Arsenal",
        team_short="ARS",
        webname="Saka",
        xP=None,
    )
