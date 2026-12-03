from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from typing import TYPE_CHECKING, get_args, override

import pytest

from lazyfpl.application.populate import populate
from lazyfpl.domain.models import CURRENT_SESSION, SESSIONS, Game

if TYPE_CHECKING:
    from lazyfpl.application.ports import Json

OLD = get_args(SESSIONS)[0]


def _rows(value: Json) -> list[dict[str, Json]]:
    assert isinstance(value, list)
    return [dict(r) for r in value if isinstance(r, Mapping)]


class FakeSource:
    def bootstrap(self) -> dict[str, Json]:
        return {
            "events": [
                {"id": 1, "deadline_time": f"{CURRENT_SESSION[:4]}-08-14T17:30:00Z"},
                {"id": 20, "deadline_time": "2025-01-04T13:30:00Z"},
            ],
            "element_types": [
                {"id": 3, "singular_name_short": "MID"},
                {"id": 5, "singular_name_short": "MNG"},
            ],
            # Live team names can differ from vaastav's; the codes are the same.
            "teams": [
                {"id": 1, "name": "Arsenal", "code": 3, "short_name": "ARS"},
                {"id": 2, "name": "Chelsea FC", "code": 8, "short_name": "CHE"},
                {"id": 3, "name": "Sunderland", "code": 56, "short_name": "SUN"},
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

    def element_summary(self, element_id: int) -> dict[str, Json]:
        assert element_id == 7
        upcoming = {
            "code": 1,
            "difficulty": 3,
            "finished": False,
            "id": 201,
            "is_home": False,
            "minutes": 0,
            "provisional_start_time": False,
            "team_h": 2,
            "team_a": 1,
        }
        played = {
            "assists": 0,
            "bonus": 3,
            "bps": 30,
            "clean_sheets": 1,
            "clearances_blocks_interceptions": 1,
            "creativity": "20.1",
            "defensive_contribution": 3,
            "element": 7,
            "expected_assists": "0.05",
            "expected_goal_involvements": "0.17",
            "expected_goals": "0.12",
            "expected_goals_conceded": "0.80",
            "fixture": 1,
            "goals_conceded": 0,
            "goals_scored": 1,
            "ict_index": "9.0",
            "influence": "40.2",
            "kickoff_time": f"{CURRENT_SESSION[:4]}-08-16T11:30:00Z",
            "minutes": 90,
            "opponent_team": 2,
            "own_goals": 0,
            "penalties_missed": 0,
            "penalties_saved": 0,
            "recoveries": 4,
            "red_cards": 0,
            "round": 1,
            "saves": 0,
            "selected": 5000,
            "starts": 1,
            "tackles": 2,
            "team_a_score": 0,
            "team_h_score": 2,
            "threat": "30.0",
            "total_points": 12,
            "transfers_balance": 0,
            "transfers_in": 0,
            "transfers_out": 0,
            "value": 100,
            "was_home": True,
            "yellow_cards": 0,
        }
        return {
            "fixtures": [
                upcoming | {"event": 20, "kickoff_time": "2025-01-04T15:00:00Z"},
                upcoming | {"event": None},  # Postponed.
                upcoming
                | {
                    "event": 21,
                    "id": 211,
                    "kickoff_time": "2025-01-11T15:00:00Z",
                    "team_h": 3,
                },
            ],
            "history": [played],
        }

    def fixtures(self) -> list[dict[str, Json]]:
        fixture: dict[str, Json] = {
            "event": 1,
            "id": 1,
            "kickoff_time": "2026-08-16T11:30:00Z",
        }
        fixture |= {"team_h": 1, "team_a": 2, "team_h_score": 2, "team_a_score": 0}
        fixture |= {"started": True, "finished": True, "finished_provisional": True}
        not_started: dict[str, Json] = {
            "started": False,
            "finished": False,
            "finished_provisional": False,
        }
        upcoming: dict[str, Json] = {"event": 20, "id": 201, "team_h": 2, "team_a": 1}
        upcoming |= not_started
        return [fixture, fixture | upcoming]

    def historic_teams(self, session: str) -> list[dict[str, Json]]:
        assert session != CURRENT_SESSION  # vaastav lags; the API has this season
        if session != OLD:
            return []
        team = {"code": 0, "draw": 0, "loss": 0, "played": 0, "points": 0}
        team |= {"position": 0, "pulse_id": 0, "unavailable": False, "win": 0}
        # vaastav's team ids need not be the live ones; the codes are the same.
        arsenal = {"id": 11, "code": 3, "name": "Arsenal", "short_name": "ARS"}
        chelsea = {"id": 12, "code": 8, "name": "Chelsea", "short_name": "CHE"}
        return [team | arsenal | {"strength": 4}, team | chelsea | {"strength": 5}]

    def historic_players(self, session: str) -> list[dict[str, Json]]:
        assert session != CURRENT_SESSION
        if session != OLD:
            return []
        # vaastav's players_raw.csv: this season's element id to the lasting code.
        return [
            {"id": "1", "code": "223340"},
            {
                "id": "2",
                "code": "999",
                "first_name": "Bukayo",
                "second_name": "Saka",
                "web_name": "B.Saka",
            },
        ]

    def historic_games(self, session: str) -> list[dict[str, Json]]:
        assert session != CURRENT_SESSION
        if session != OLD:
            return []
        # A season before starts, expected_* and defensive_contribution existed.
        row = {
            "assists": 0,
            "bonus": 2,
            "bps": 25,
            "clean_sheets": 0,
            "creativity": 0,
            "element": 1,
            "fixture": 1,
            "goals_conceded": 1,
            "goals_scored": 1,
            "GW": 1,
            "ict_index": 0,
            "influence": 0,
            "kickoff_time": "2020-09-12T11:30:00Z",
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
            "team_a_score": 1,
            "team_h_score": 2,
            "team": "Arsenal",
            "threat": 0,
            "total_points": 9,
            "transfers_balance": 0,
            "transfers_in": 0,
            "transfers_out": 0,
            "value": 55,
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

    def load_model(self) -> bytes | None:
        raise NotImplementedError

    def save_model(self, model: bytes) -> None:
        raise NotImplementedError


def snapshot(source: FakeSource) -> tuple[list[Game], dict[int, int]]:
    repo = MemoryRepository()
    populate(source, repo)
    assert repo.snapshot is not None
    return repo.snapshot


def test_populate_builds_denormalized_games() -> None:
    assert CURRENT_SESSION in get_args(SESSIONS)
    games, prices = snapshot(FakeSource())
    assert prices == {7: 100}  # the manager is gone

    old, _, played, *upcoming = games
    fields = {"player_id", "player_code", "points", "opponent", "team_code", "upcoming"}
    assert old.model_dump(include=fields | {"opponent_code"}) == {
        "player_id": 7,
        "player_code": 223340,
        "points": 9,
        "opponent": "Chelsea",
        "opponent_code": 8,
        "team_code": 3,
        "upcoming": False,
    }
    assert (played.session, played.team, played.opponent) == (
        CURRENT_SESSION,
        "Arsenal",
        "Chelsea FC",
    )
    assert [(g.is_home, g.opponent, g.gw, g.fixture) for g in upcoming] == [
        (False, "Chelsea FC", 20, 201),
        (False, "Sunderland", 21, 211),
    ]
    assert all(g.upcoming and g.points is None for g in upcoming)
    # Each upcoming game knows its gameweek's deadline, when bootstrap has it.
    assert [g.deadline for g in upcoming] == [
        dt.datetime(2025, 1, 4, 13, 30, tzinfo=dt.UTC),
        None,
    ]
    assert {g.position for g in games} == {"MID"}


def test_populate_keeps_each_played_games_stats() -> None:
    games, _ = snapshot(FakeSource())
    played = {g.session: g for g in games if g.player_id == 7 and not g.upcoming}
    stats = {"fixture", "goals_scored", "value", "team_h_score", "starts"}
    stats |= {"expected_goals", "defensive_contribution"}
    assert played[OLD].model_dump(include=stats) == {
        "fixture": 1,
        "goals_scored": 1,
        "value": 55,
        "team_h_score": 2,
        "starts": None,  # the season has no such column
        "expected_goals": None,
        "defensive_contribution": None,
    }
    assert played[CURRENT_SESSION].model_dump(include=stats) == {
        "fixture": 1,
        "goals_scored": 1,
        "value": 100,
        "team_h_score": 2,
        "starts": 1,
        "expected_goals": 0.12,
        "defensive_contribution": 3,
    }


def test_populate_keeps_players_who_left_without_a_price() -> None:
    games, prices = snapshot(FakeSource())
    left = [g for g in games if g.player_code == 999]
    assert [(g.player_id, g.player, g.webname, g.session) for g in left] == [
        (2, "Bukayo Saka", "B.Saka", OLD)
    ]
    assert prices == {7: 100}


class TrimmedSource(FakeSource):
    """Drops columns populate never reads: a vaastav change there must not break it."""

    @override
    def historic_games(self, session: str) -> list[dict[str, Json]]:
        rows = super().historic_games(session)
        return [{k: v for k, v in r.items() if k != "xP"} for r in rows]

    @override
    def historic_teams(self, session: str) -> list[dict[str, Json]]:
        rows = super().historic_teams(session)
        unread = {"pulse_id", "strength"}
        return [{k: v for k, v in r.items() if k not in unread} for r in rows]

    @override
    def element_summary(self, element_id: int) -> dict[str, Json]:
        summary = super().element_summary(element_id)
        fixtures, history = _rows(summary["fixtures"]), _rows(summary["history"])
        return {
            "fixtures": [
                {k: v for k, v in r.items() if k != "difficulty"} for r in fixtures
            ],
            "history": [
                {k: v for k, v in r.items() if k != "ict_index"} for r in history
            ],
        }


def test_populate_ignores_columns_it_does_not_read() -> None:
    assert snapshot(TrimmedSource()) == snapshot(FakeSource())


class TransferSource(FakeSource):
    """Palmer, at Arsenal now, played for Chelsea in fixture 1, at Saka's Arsenal."""

    @override
    def bootstrap(self) -> dict[str, Json]:
        bootstrap = super().bootstrap()
        elements = _rows(bootstrap["elements"])
        palmer = elements[0] | {"id": 9, "code": 244851, "web_name": "Palmer"}
        return bootstrap | {"elements": [*elements, palmer]}

    @override
    def element_summary(self, element_id: int) -> dict[str, Json]:
        summary = super().element_summary(7)
        if element_id == 7:
            return summary
        played = _rows(summary["history"])[0] | {"opponent_team": 1, "was_home": False}
        return {"fixtures": [], "history": [played]}


def test_populate_drops_games_not_finished() -> None:
    class InProgressSource(FakeSource):
        @override
        def fixtures(self) -> list[dict[str, Json]]:
            return [f | {"finished": False} for f in super().fixtures()]

    games, _ = snapshot(InProgressSource())
    assert not [g for g in games if g.session == CURRENT_SESSION and not g.upcoming]
    # Fixture 1 stays to play, so its gameweek does not count as finished.
    assert sorted(g.gw for g in games if g.upcoming) == [1, 20, 21]


def test_populate_takes_this_seasons_team_from_the_fixture() -> None:
    games, _ = snapshot(TransferSource())
    played = [g for g in games if g.session == CURRENT_SESSION and not g.upcoming]
    assert [(g.webname, g.team, g.opponent, g.is_home) for g in played] == [
        ("Saka", "Arsenal", "Chelsea FC", True),
        ("Palmer", "Chelsea FC", "Arsenal", False),
    ]


class ZeroFilledSource(FakeSource):
    """In GW1 every player with minutes has 0 xG: vaastav lacks it there."""

    @override
    def historic_games(self, session: str) -> list[dict[str, Json]]:
        if session != OLD:
            return super().historic_games(session)
        row = super().historic_games(OLD)[0]
        row |= {"expected_goals": "0", "expected_assists": "0.1", "starts": "1"}
        return [
            row,
            row | {"element": 2, "minutes": 0, "starts": "0"},
            row | {"GW": 2, "fixture": 2, "expected_goals": "0.3"},
        ]


def test_populate_blanks_zero_filled_gameweeks() -> None:
    games, _ = snapshot(ZeroFilledSource())
    assert [
        (g.gw, g.minutes, g.expected_goals, g.expected_assists, g.starts)
        for g in games
        if g.session == OLD
    ] == [(1, 90, None, 0.1, 1), (1, 0, None, 0.1, 0), (2, 90, 0.3, 0.1, 1)]


def test_populate_drops_repeated_rows() -> None:
    class RepeatingSource(FakeSource):
        @override
        def historic_games(self, session: str) -> list[dict[str, Json]]:
            rows = super().historic_games(session)
            return rows + [r | {"total_points": 1} for r in rows[:1]]

    games, _ = snapshot(RepeatingSource())
    assert [(g.player_code, g.points) for g in games if g.session == OLD] == [
        (223340, 9),
        (999, 9),
    ]


SECOND = get_args(SESSIONS)[1]


class TwoSeasonSource(FakeSource):
    """Adds a second past season. Element 7 is a player who left; Saka is element 5."""

    @override
    def historic_teams(self, session: str) -> list[dict[str, Json]]:
        return super().historic_teams(OLD if session == SECOND else session)

    @override
    def historic_players(self, session: str) -> list[dict[str, Json]]:
        if session != SECOND:
            return super().historic_players(session)
        return [{"id": "5", "code": "223340"}, {"id": "7", "code": "999"}]

    @override
    def historic_games(self, session: str) -> list[dict[str, Json]]:
        if session != SECOND:
            return super().historic_games(session)
        row = super().historic_games(OLD)[0]
        return [row | {"element": 5}, row | {"element": 7, "total_points": 1}]


def test_populate_joins_each_season_on_its_own_element_ids() -> None:
    assert SECOND != CURRENT_SESSION
    games, _ = snapshot(TwoSeasonSource())
    assert [
        (g.player_id, g.player_code, g.points) for g in games if g.session == SECOND
    ] == [(7, 223340, 9), (7, 999, 1)]


def test_populate_refuses_a_season_lazyfpl_does_not_know() -> None:
    class NextSeasonSource(FakeSource):
        @override
        def bootstrap(self) -> dict[str, Json]:
            year = int(CURRENT_SESSION[:4]) + 1
            events = [{"id": 1, "deadline_time": f"{year}-08-14T17:30:00Z"}]
            return super().bootstrap() | {"events": events}

    repo = MemoryRepository()
    with pytest.raises(RuntimeError, match="SESSIONS"):
        populate(NextSeasonSource(), repo)
    assert repo.snapshot is None
