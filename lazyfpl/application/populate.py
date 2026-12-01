"""Populate use case: rebuild the snapshot from vaastav's history and the FPL API."""

from __future__ import annotations

import concurrent.futures
import datetime
from typing import get_args

import pydantic

from lazyfpl.application.ports import FplSource, Repository, Track, untracked
from lazyfpl.domain.models import CURRENT_SESSION, POSITIONS, SESSIONS, Game

# vaastav writes goalkeepers as "GK"; anything else (e.g. assistant managers) is
# not a player.
HISTORIC_POSITIONS = {"GK", *get_args(POSITIONS)}


class HistoricGame(pydantic.BaseModel):
    assists: int
    bonus: int
    bps: int
    clean_sheets: int
    creativity: float
    element: int
    fixture: float
    goals_conceded: float
    goals_scored: float
    gw: int = pydantic.Field(alias="GW")
    ict_index: float
    influence: float
    kickoff_time: datetime.datetime
    minutes: int
    name: str
    opponent_team: int
    own_goals: int
    penalties_missed: int
    penalties_saved: int
    position: POSITIONS
    red_cards: int
    round: int
    saves: int
    selected: int
    team_a_score: int
    team_h_score: int
    team: str
    threat: float
    total_points: int
    transfers_balance: int
    transfers_in: int
    transfers_out: int
    value: int
    was_home: bool
    xP: float
    yellow_cards: int

    @pydantic.field_validator("position", mode="before")
    def gk_to_gkp(cls, value: str) -> str:
        return "GKP" if value == "GK" else value


class HistoricTeam(pydantic.BaseModel):
    code: int
    draw: int
    id: int
    loss: int
    name: str
    played: int
    points: int
    position: int
    pulse_id: int
    short_name: str
    strength: int
    unavailable: bool
    win: int


class UpcomingGame(pydantic.BaseModel):
    code: int
    difficulty: int
    event_name: str | None = pydantic.Field(default=None)
    event: int | None = pydantic.Field(default=None)
    finished: bool
    gw: int | None = pydantic.Field(alias="event")
    id: int
    is_home: bool
    kickoff_time: datetime.datetime | None = pydantic.Field(default=None)
    minutes: int
    provisional_start_time: bool
    team_a_score: int | None = pydantic.Field(default=None)
    team_a: int
    team_h_score: int | None = pydantic.Field(default=None)
    team_h: int


def full_name(element: dict) -> str:
    return f"{element['first_name']} {element['second_name']}"


def populate(
    source: FplSource,
    repo: Repository,
    track: Track = untracked,
) -> None:
    """Fetches everything first, then swaps the snapshot: a failed download
    leaves the previous data in place."""
    bootstrap = source.bootstrap()
    if (year := bootstrap["events"][0]["deadline_time"][:4]) != CURRENT_SESSION[:4]:
        msg = (
            f"FPL is in {year}, lazyfpl knows up to {CURRENT_SESSION}:"
            " add the season to SESSIONS in lazyfpl/domain/models.py."
        )
        raise RuntimeError(msg)
    kinds = {t["id"]: t["singular_name_short"] for t in bootstrap["element_types"]}
    elements = {
        e["id"]: e
        for e in bootstrap["elements"]
        if kinds[e["element_type"]] in get_args(POSITIONS)
    }

    teams = {
        session: [
            HistoricTeam.model_validate(t) for t in source.historic_teams(session)
        ]
        for session in get_args(SESSIONS)
    }
    by_name = {(s, t.name): t for s, ts in teams.items() for t in ts}
    by_id = {(s, t.id): t for s, ts in teams.items() for t in ts}
    # Live team id to vaastav's team, by code: names can differ ("Ipswich Town").
    current = {t.code: t for t in teams[CURRENT_SESSION]}
    live_teams = {
        t["id"]: current[t["code"]] for t in bootstrap["teams"] if t["code"] in current
    }

    def game(
        element: dict,
        session: str,
        team: HistoricTeam,
        opponent: HistoricTeam,
        **fields: object,
    ) -> Game:
        return Game.model_validate(
            {
                "news": element["news"],
                "opponent": opponent.name,
                "opponent_short": opponent.short_name,
                "opponent_strength": opponent.strength,
                "player_id": element["id"],
                "player_code": element["code"],
                "player": full_name(element),
                "session": session,
                "team": team.name,
                "team_short": team.short_name,
                "team_strength": team.strength,
                "webname": element["web_name"],
                **fields,
            }
        )

    games = list[Game]()
    # Element ids change every season and names are not unique; codes are both.
    live = {e["code"]: e for e in elements.values()}
    for session in get_args(SESSIONS):
        # This season's element id to the live element.
        players = {
            int(p["id"]): live[int(p["code"])]
            for p in source.historic_players(session)
            if int(p["code"]) in live
        }
        rows = source.historic_games(session)
        for row in track(rows, f"Populate games: {session}", len(rows)):
            if row.get("position") not in HISTORIC_POSITIONS:
                continue
            historic = HistoricGame.model_validate(row)
            if (
                historic.element not in players
                or (session, historic.team) not in by_name
                or (session, historic.opponent_team) not in by_id
            ):
                continue
            games.append(
                game(
                    players[historic.element],
                    session,
                    by_name[session, historic.team],
                    by_id[session, historic.opponent_team],
                    gw=historic.gw,
                    is_home=historic.was_home,
                    kickoff=historic.kickoff_time,
                    minutes=historic.minutes,
                    points=historic.total_points,
                    position=historic.position,
                    selected=historic.selected,
                    upcoming=False,
                )
            )

    with concurrent.futures.ThreadPoolExecutor() as pool:
        fixtures = list(
            track(
                pool.map(source.element_fixtures, elements),
                "Populate upcoming games",
                len(elements),
            )
        )

    for element, element_fixtures in zip(elements.values(), fixtures):
        team = element["team"]
        for row in element_fixtures:
            upcoming = UpcomingGame.model_validate(row)
            if upcoming.gw is None or upcoming.kickoff_time is None:
                continue  # Postponed.
            home = team == upcoming.team_h
            opponent = upcoming.team_a if home else upcoming.team_h
            if team not in live_teams or opponent not in live_teams:
                continue
            games.append(
                game(
                    element,
                    CURRENT_SESSION,
                    live_teams[team],
                    live_teams[opponent],
                    gw=upcoming.gw,
                    is_home=home,
                    kickoff=upcoming.kickoff_time,
                    minutes=None,
                    points=None,
                    position=kinds[element["element_type"]],
                    selected=-1,
                    upcoming=True,
                )
            )

    repo.replace(
        games,
        {pid: e["now_cost"] for pid, e in elements.items()},
    )
