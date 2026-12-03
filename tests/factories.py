from __future__ import annotations

import datetime as dt
import itertools
from typing import TYPE_CHECKING

from lazyfpl.domain.ids import PlayerCode, PlayerId
from lazyfpl.domain.models import Game, Player

if TYPE_CHECKING:
    from collections.abc import Sequence

KICKOFF = dt.datetime(2024, 8, 17, 15, tzinfo=dt.UTC)
TEAMS = (  # code, name, short name
    (3, "Arsenal", "ARS"),
    (8, "Chelsea", "CHE"),
    (14, "Liverpool", "LIV"),
    (43, "Man City", "MCI"),
)
SQUAD = ("DEF", "MID", "FWD")  # every team's players, by slot
ROUNDS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))  # (home, away)


def game(n: int, **overrides: object) -> Game:
    """The n-th weekly game of player 1 (Arsenal, at home vs Chelsea)."""
    fields: dict[str, object] = {
        "fixture": n + 1,
        "gw": n + 1,
        "is_home": True,
        "kickoff": KICKOFF + dt.timedelta(weeks=n),
        "minutes": 45 + (n % 2) * 45,
        "news": "",
        "opponent": "Chelsea",
        "opponent_short": "CHE",
        "opponent_code": 8,
        "player_id": 1,
        "player_code": 223340,
        "player": "Bukayo Saka",
        "points": n % 5,
        "position": "MID",
        "selected": 1000,
        "session": "2024-25",
        "team": "Arsenal",
        "team_short": "ARS",
        "team_code": 3,
        "upcoming": False,
        "webname": "Saka",
    }
    if overrides.get("upcoming"):
        fields |= {"minutes": None, "points": None, "selected": -1}
    return Game.model_validate(fields | overrides)


def unplayed(g: Game) -> Game:
    """g before kickoff: no minutes, points or match stats; the fixture id stays."""
    stats = {k: None for k, f in Game.model_fields.items() if not f.is_required()}
    return g.model_copy(
        update=stats
        | {"fixture": g.fixture, "minutes": None, "points": None, "selected": -1}
        | {"upcoming": True}
    )


def league(played: int, upcoming: Sequence[int] = ()) -> list[Game]:
    """Four teams of three players (DEF, MID, FWD) in a round robin, a week apart:
    gameweeks 1 to `played` are played, one fixture each; then one gameweek to play
    per item of `upcoming`, every team playing that many fixtures (2: a double, 0: a
    blank). Fixture ids count up from 1, two per round."""
    games = []
    rounds = itertools.cycle(ROUNDS)
    fixture = 0
    for week, count in enumerate([1] * played + list(upcoming)):
        for k in range(count):
            for home, away in next(rounds):
                fixture += 1
                hs, as_ = fixture % 3, fixture % 2  # home and away goals
                for team, opp, is_home in ((home, away, True), (away, home, False)):
                    code, name, short = TEAMS[team]
                    opp_code, opp_name, opp_short = TEAMS[opp]
                    gf, ga = (hs, as_) if is_home else (as_, hs)
                    for slot, position in enumerate(SQUAD):
                        g = game(
                            week,
                            kickoff=KICKOFF + dt.timedelta(weeks=week, days=3 * k),
                            is_home=is_home,
                            opponent=opp_name,
                            opponent_short=opp_short,
                            opponent_code=opp_code,
                            player_id=3 * team + slot + 1,
                            player_code=100 * code + slot,
                            player=f"{name} {position}",
                            webname=f"{short}{slot}",
                            position=position,
                            team=name,
                            team_short=short,
                            team_code=code,
                            fixture=fixture,
                            minutes=90 - 15 * slot,
                            points=(fixture + slot) % 7,
                            goals_scored=gf if position == "FWD" else 0,
                            assists=gf if position == "MID" else 0,
                            clean_sheets=int(ga == 0),
                            goals_conceded=ga,
                            saves=0,
                            bonus=(fixture + slot) % 4,
                            starts=1,
                            expected_goals=0.4 * gf if position == "FWD" else 0.1,
                            expected_assists=0.3 * gf if position == "MID" else 0.1,
                            defensive_contribution=4 * slot,
                            value=50 + 10 * slot,
                            team_h_score=hs,
                            team_a_score=as_,
                        )
                        games.append(g if week < played else unplayed(g))
    return games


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
