"""Populate use case: rebuild the snapshot from vaastav's history and the FPL API."""

from __future__ import annotations

import concurrent.futures
import datetime
import functools
from typing import Callable, Iterable, TypeVar, get_args

import pydantic

from lazyfpl.application.ports import FplSource, Repository
from lazyfpl.domain.models import CURRENT_SESSION, POSITIONS, SESSIONS, Game

T = TypeVar("T")
Track = Callable[[Iterable[T], str, int], Iterable[T]]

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


def _untracked(items: Iterable[T], desc: str, total: int) -> Iterable[T]:
    return items


def full_name(element: dict) -> str:
    return f"{element['first_name']} {element['second_name']}"


def name_matcher(ids: dict[str, int]) -> Callable[[str], int | None]:
    """Maps a historic player name onto a current id, tolerating name variations."""

    @functools.cache
    def find(name: str) -> int | None:
        wanted = name.casefold()
        for dname, pid in ids.items():
            have = dname.casefold()
            if (
                have == wanted
                or all(n in have for n in wanted.split())
                or all(n in wanted for n in have.split())
            ):
                return pid
        return None

    return find


def populate(
    source: FplSource,
    repo: Repository,
    track: Track = _untracked,
) -> None:
    """Fetches everything first, then swaps the snapshot: a failed download
    leaves the previous data in place."""
    bootstrap = source.bootstrap()
    kinds = {t["id"]: t["singular_name_short"] for t in bootstrap["element_types"]}
    elements = {
        e["id"]: e
        for e in bootstrap["elements"]
        if kinds[e["element_type"]] in get_args(POSITIONS)
    }
    live_teams = {t["id"]: t["name"] for t in bootstrap["teams"]}

    teams = {
        session: [
            HistoricTeam.model_validate(t) for t in source.historic_teams(session)
        ]
        for session in get_args(SESSIONS)
    }
    by_name = {(s, t.name): t for s, ts in teams.items() for t in ts}
    by_id = {(s, t.id): t for s, ts in teams.items() for t in ts}

    def game(
        element: dict,
        session: str,
        team: HistoricTeam | None,
        opponent: HistoricTeam | None,
        **fields: object,
    ) -> Game | None:
        if team is None or opponent is None:
            return None
        return Game.model_validate(
            {
                "news": element["news"],
                "opponent": opponent.name,
                "opponent_short": opponent.short_name,
                "opponent_strength": opponent.strength,
                "player_id": element["id"],
                "player": full_name(element),
                "session": session,
                "team": team.name,
                "team_short": team.short_name,
                "team_strength": team.strength,
                "webname": element["web_name"],
                **fields,
            }
        )

    games = list[Game | None]()
    find = name_matcher({full_name(e): pid for pid, e in elements.items()})
    for session in get_args(SESSIONS):
        rows = source.historic_games(session)
        for row in track(rows, f"Populate games: {session}", len(rows)):
            if row.get("position") not in HISTORIC_POSITIONS:
                continue
            historic = HistoricGame.model_validate(row)
            if (pid := find(historic.name)) is None:
                continue
            games.append(
                game(
                    elements[pid],
                    session,
                    by_name.get((session, historic.team)),
                    by_id.get((session, historic.opponent_team)),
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
        team = live_teams[element["team"]]
        for row in element_fixtures:
            upcoming = UpcomingGame.model_validate(row)
            if upcoming.gw is None or upcoming.kickoff_time is None:
                continue  # Postponed.
            home = live_teams[upcoming.team_h]
            away = live_teams[upcoming.team_a]
            games.append(
                game(
                    element,
                    CURRENT_SESSION,
                    by_name.get((CURRENT_SESSION, team)),
                    by_name.get((CURRENT_SESSION, away if team == home else home)),
                    gw=upcoming.gw,
                    is_home=team == home,
                    kickoff=upcoming.kickoff_time,
                    minutes=None,
                    points=None,
                    position=kinds[element["element_type"]],
                    selected=-1,
                    upcoming=True,
                )
            )

    repo.replace(
        [g for g in games if g is not None],
        {pid: e["now_cost"] for pid, e in elements.items()},
    )
