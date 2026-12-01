from __future__ import annotations

from typing import get_args

from lazyfpl.application.populate import populate
from lazyfpl.domain.models import CURRENT_SESSION, SESSIONS, Game


class FakeSource:
    def bootstrap(self) -> dict:
        return {
            "element_types": [
                {"id": 3, "singular_name_short": "MID"},
                {"id": 5, "singular_name_short": "MNG"},
            ],
            "teams": [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Chelsea"}],
            "elements": [
                {
                    "id": 7,
                    "element_type": 3,
                    "first_name": "Bukayo",
                    "second_name": "Saka",
                    "web_name": "Saka",
                    "news": "",
                    "now_cost": 100,
                    "team": 1,
                },
                {  # An assistant manager: an element, but not a player.
                    "id": 8,
                    "element_type": 5,
                    "first_name": "Mikel",
                    "second_name": "Arteta",
                    "web_name": "Arteta",
                    "news": "",
                    "now_cost": 15,
                    "team": 1,
                },
            ],
        }

    def element_fixtures(self, element_id: int) -> list[dict]:
        assert element_id == 7
        upcoming = {
            "code": 1,
            "difficulty": 3,
            "finished": False,
            "id": 1,
            "is_home": False,
            "minutes": 0,
            "provisional_start_time": False,
            "team_h": 2,
            "team_a": 1,
        }
        return [
            upcoming | {"event": 20, "kickoff_time": "2025-01-04T15:00:00Z"},
            upcoming | {"event": None},  # Postponed.
        ]

    def historic_teams(self, session: str) -> list[dict]:
        if session != CURRENT_SESSION:
            return []
        team = {"code": 0, "draw": 0, "loss": 0, "played": 0, "points": 0}
        team |= {"position": 0, "pulse_id": 0, "unavailable": False, "win": 0}
        return [
            team | {"id": 1, "name": "Arsenal", "short_name": "ARS", "strength": 4},
            team | {"id": 2, "name": "Chelsea", "short_name": "CHE", "strength": 5},
        ]

    def historic_games(self, session: str) -> list[dict]:
        if session != CURRENT_SESSION:
            return []
        row = {
            "assists": 0,
            "bonus": 0,
            "bps": 0,
            "clean_sheets": 0,
            "creativity": 0,
            "element": 1,
            "fixture": 1,
            "goals_conceded": 0,
            "goals_scored": 0,
            "GW": 1,
            "ict_index": 0,
            "influence": 0,
            "kickoff_time": "2024-08-17T11:30:00Z",
            "minutes": 90,
            "name": "Bukayo Saka",
            "opponent_team": 2,
            "own_goals": 0,
            "penalties_missed": 0,
            "penalties_saved": 0,
            "position": "MID",
            "red_cards": 0,
            "round": 1,
            "saves": 0,
            "selected": 5000,
            "team_a_score": 0,
            "team_h_score": 2,
            "team": "Arsenal",
            "threat": 0,
            "total_points": 9,
            "transfers_balance": 0,
            "transfers_in": 0,
            "transfers_out": 0,
            "value": 100,
            "was_home": True,
            "xP": 5.0,
            "yellow_cards": 0,
        }
        return [
            row,
            row | {"name": "Mikel Arteta", "position": "AM"},
            row | {"name": "Nobody Known"},
        ]

    def picks(self) -> list[int]:
        return []


class MemoryRepository:
    def __init__(self) -> None:
        self.snapshot: tuple[list[Game], dict[int, int]] | None = None

    def games(self) -> list[Game]:
        raise NotImplementedError

    def prices(self) -> dict[int, int]:
        raise NotImplementedError

    def replace(self, games: list[Game], prices: dict[int, int]) -> None:
        self.snapshot = games, prices

    def load_model(self, player_id: int) -> bytes | None:
        raise NotImplementedError

    def save_model(self, player_id: int, model: bytes) -> None:
        raise NotImplementedError


def test_populate_builds_denormalized_games() -> None:
    assert CURRENT_SESSION in get_args(SESSIONS)
    repo = MemoryRepository()
    populate(FakeSource(), repo)

    assert repo.snapshot is not None
    games, prices = repo.snapshot
    assert prices == {7: 100}  # the manager is gone

    played, upcoming = games
    assert played.model_dump(
        include={"player_id", "points", "opponent", "upcoming"}
    ) == {
        "player_id": 7,
        "points": 9,
        "opponent": "Chelsea",
        "upcoming": False,
    }
    assert (played.team_strength, played.opponent_strength) == (4, 5)
    assert upcoming.upcoming and upcoming.points is None
    assert (upcoming.is_home, upcoming.opponent, upcoming.gw) == (False, "Chelsea", 20)
    assert upcoming.position == "MID"
