from __future__ import annotations

from typing import get_args

import pytest

from lazyfpl.application.populate import populate
from lazyfpl.domain.models import CURRENT_SESSION, SESSIONS, Game


class FakeSource:
    def bootstrap(self) -> dict:
        return {
            "events": [{"deadline_time": f"{CURRENT_SESSION[:4]}-08-14T17:30:00Z"}],
            "element_types": [
                {"id": 3, "singular_name_short": "MID"},
                {"id": 5, "singular_name_short": "MNG"},
            ],
            # Live team names can differ from vaastav's; the codes are the same.
            "teams": [
                {"id": 1, "name": "Arsenal", "code": 3},
                {"id": 2, "name": "Chelsea FC", "code": 8},
                {"id": 3, "name": "Sunderland", "code": 56},  # vaastav lacks it
            ],
            "elements": [
                {
                    "id": 7,
                    "code": 223340,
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
                    "code": 37605,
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
            upcoming
            | {"event": 21, "kickoff_time": "2025-01-11T15:00:00Z", "team_h": 3},
        ]

    def historic_teams(self, session: str) -> list[dict]:
        if session != CURRENT_SESSION:
            return []
        team = {"code": 0, "draw": 0, "loss": 0, "played": 0, "points": 0}
        team |= {"position": 0, "pulse_id": 0, "unavailable": False, "win": 0}
        # vaastav's team ids need not be the live ones; the codes are the same.
        arsenal = {"id": 11, "code": 3, "name": "Arsenal", "short_name": "ARS"}
        chelsea = {"id": 12, "code": 8, "name": "Chelsea", "short_name": "CHE"}
        return [team | arsenal | {"strength": 4}, team | chelsea | {"strength": 5}]

    def historic_players(self, session: str) -> list[dict]:
        if session != CURRENT_SESSION:
            return []
        # vaastav's players_raw.csv: this season's element id to the lasting code.
        return [{"id": "1", "code": "223340"}, {"id": "2", "code": "999"}]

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
            "name": "B. Saka",  # names do not join; codes do
            "opponent_team": 12,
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
            row | {"element": 2, "name": "Bukayo Saka"},  # a namesake who left
            row | {"element": 3, "name": "Nobody Known"},  # no players_raw row
        ]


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
        include={"player_id", "player_code", "points", "opponent", "upcoming"}
    ) == {
        "player_id": 7,
        "player_code": 223340,
        "points": 9,
        "opponent": "Chelsea",
        "upcoming": False,
    }
    assert (played.team_strength, played.opponent_strength) == (4, 5)
    assert upcoming.upcoming and upcoming.points is None
    assert (upcoming.is_home, upcoming.opponent, upcoming.gw) == (False, "Chelsea", 20)
    assert upcoming.position == "MID"


class TrimmedSource(FakeSource):
    """Drops columns populate never reads: a vaastav change there must not break it."""

    def historic_games(self, session: str) -> list[dict]:
        rows = super().historic_games(session)
        return [{k: v for k, v in r.items() if k != "xP"} for r in rows]

    def historic_teams(self, session: str) -> list[dict]:
        rows = super().historic_teams(session)
        return [{k: v for k, v in r.items() if k != "pulse_id"} for r in rows]

    def element_fixtures(self, element_id: int) -> list[dict]:
        rows = super().element_fixtures(element_id)
        return [{k: v for k, v in r.items() if k != "difficulty"} for r in rows]


def test_populate_ignores_columns_it_does_not_read() -> None:
    full, trimmed = MemoryRepository(), MemoryRepository()
    populate(FakeSource(), full)
    populate(TrimmedSource(), trimmed)
    assert trimmed.snapshot == full.snapshot


OLD = get_args(SESSIONS)[0]


class TwoSeasonSource(FakeSource):
    """Adds an older season. Element 7 is another player then; Saka is element 5."""

    def historic_teams(self, session: str) -> list[dict]:
        return super().historic_teams(CURRENT_SESSION if session == OLD else session)

    def historic_players(self, session: str) -> list[dict]:
        if session != OLD:
            return super().historic_players(session)
        return [{"id": "5", "code": "223340"}, {"id": "7", "code": "999"}]

    def historic_games(self, session: str) -> list[dict]:
        if session != OLD:
            return super().historic_games(session)
        row = super().historic_games(CURRENT_SESSION)[0]
        return [row | {"element": 5}, row | {"element": 7, "total_points": 1}]


def test_populate_joins_each_season_on_its_own_element_ids() -> None:
    assert OLD != CURRENT_SESSION
    repo = MemoryRepository()
    populate(TwoSeasonSource(), repo)

    assert repo.snapshot is not None
    games, _ = repo.snapshot
    assert [(g.player_id, g.points) for g in games if g.session == OLD] == [(7, 9)]


def test_populate_refuses_a_season_lazyfpl_does_not_know() -> None:
    class NextSeasonSource(FakeSource):
        def bootstrap(self) -> dict:
            year = int(CURRENT_SESSION[:4]) + 1
            events = [{"deadline_time": f"{year}-08-14T17:30:00Z"}]
            return super().bootstrap() | {"events": events}

    repo = MemoryRepository()
    with pytest.raises(RuntimeError, match="SESSIONS"):
        populate(NextSeasonSource(), repo)
    assert repo.snapshot is None
