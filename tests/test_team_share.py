from __future__ import annotations

from typing import TYPE_CHECKING

from lazyfpl.domain.history import History
from lazyfpl.domain.team_share import explained_points
from tests.factories import game

if TYPE_CHECKING:
    from collections.abc import Mapping


def points(*rows: Mapping[str, object]) -> list[float]:
    """explained_points of each row, in the order given (History sorts by code)."""
    base = {
        "minutes": 90,
        "goals_scored": 0,
        "assists": 0,
        "clean_sheets": 0,
        "goals_conceded": 0,
        "saves": 0,
        "bonus": 0,
        "defensive_contribution": 0,
        "team_h_score": 0,
        "team_a_score": 0,
        "points": 0,
    }
    games = [
        game(n, fixture=n + 1, player_code=n + 1, **{**base, **row})
        for n, row in enumerate(rows)
    ]
    h = History(games)
    code_to_row = {int(c): i for i, c in enumerate(h.r["code"])}
    out = explained_points(h)
    return [float(out[code_to_row[n + 1]]) for n in range(len(rows))]


def test_def_2025_26_every_component() -> None:
    def_ = {"position": "DEF", "session": "2025-26"}
    full = def_ | {
        "goals_scored": 1,
        "assists": 1,
        "clean_sheets": 1,
        "bonus": 3,
        "defensive_contribution": 10,
    }
    got = points(full, full | {"defensive_contribution": 9})
    assert got == [
        2 + 6 + 3 + 4 + 3 + 2,  # 60+ minutes, goal, assist, clean sheet, bonus, DC
        2 + 6 + 3 + 4 + 3,  # one short of the DC threshold
    ]


def test_def_minutes_and_goals_conceded() -> None:
    def_ = {"position": "DEF", "session": "2024-25", "goals_conceded": 3}
    assert points(def_, def_ | {"minutes": 59}) == [
        2 - 1,  # 60+ minutes, 3 conceded
        1 - 1,  # 1-59 minutes, 3 conceded
    ]


def test_gkp_goal_worth_10_from_2024_25_and_6_before() -> None:
    gkp = {"position": "GKP", "goals_scored": 1, "saves": 7, "goals_conceded": 3}
    got = points(gkp | {"session": "2024-25"}, gkp | {"session": "2023-24"})
    assert got == [
        2 + 10 + 2 - 1,  # 60+ minutes, goal, 7 saves, 3 conceded
        2 + 6 + 2 - 1,
    ]


def test_clean_sheet_by_position() -> None:
    cs = {"clean_sheets": 1, "session": "2024-25"}
    assert points(
        {"position": "GKP"} | cs,
        {"position": "MID"} | cs,
        {"position": "FWD"} | cs,
    ) == [
        2 + 4,  # 60+ minutes, clean sheet
        2 + 1,
        2 + 0,
    ]


def test_mid_and_fwd_goals_ignore_saves_and_goals_conceded() -> None:
    extra = {"goals_scored": 1, "saves": 6, "goals_conceded": 4, "session": "2024-25"}
    assert points({"position": "MID"} | extra, {"position": "FWD"} | extra) == [
        2 + 5,  # 60+ minutes, goal
        2 + 4,
    ]


def test_mid_defensive_contribution_from_2025_26() -> None:
    mid = {"position": "MID", "defensive_contribution": 12}
    got = points(
        mid | {"session": "2025-26"},
        mid | {"session": "2024-25"},
        mid | {"session": "2025-26", "defensive_contribution": 11},
    )
    assert got == [
        2 + 2,  # 60+ minutes, DC
        2,  # no DC points before 2025-26
        2,  # one short of the MID threshold
    ]
