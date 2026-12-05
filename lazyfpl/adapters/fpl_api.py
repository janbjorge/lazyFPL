"""FplSource port over HTTP: the official FPL API and vaastav's history CSVs."""

from __future__ import annotations

import csv
import datetime as dt
import http
import io
import math
import time
from typing import Literal

import pydantic
import requests

from lazyfpl.application.ports import (
    Bootstrap,
    HistoricGame,
    Person,
    Summary,
    Team,
    UpcomingGame,
)
from lazyfpl.domain.models import POSITIONS
from lazyfpl.domain.planner import Kind

API = "https://fantasy.premierleague.com/api"
HISTORY = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
TIMEOUT = 30
TRIES = 3
OVERALL = 314
PAGE = 50

# vaastav's cells are text: a stat the season lacks is a blank cell or no column.
type _Stat[T] = T | Literal[""] | None


class _GameRow(pydantic.BaseModel):
    """A row of vaastav's merged_gw.csv."""

    element: int
    GW: int
    kickoff_time: dt.datetime
    minutes: int
    opponent_team: int
    # Goalkeepers are "GK"; "AM" rows are assistant managers, not players.
    position: POSITIONS | Literal["GK", "AM"]
    selected: int
    team: str
    total_points: int
    was_home: bool
    fixture: _Stat[int] = None
    goals_scored: _Stat[int] = None
    assists: _Stat[int] = None
    clean_sheets: _Stat[int] = None
    goals_conceded: _Stat[int] = None
    saves: _Stat[int] = None
    bonus: _Stat[int] = None
    starts: _Stat[int] = None
    expected_goals: _Stat[float] = None
    expected_assists: _Stat[float] = None
    defensive_contribution: _Stat[int] = None
    value: _Stat[int] = None
    team_h_score: _Stat[int] = None
    team_a_score: _Stat[int] = None


class _PlayerRow(pydantic.BaseModel):
    """A row of vaastav's players_raw.csv; some seasons lack the names."""

    code: int
    id: int
    first_name: str = ""
    second_name: str = ""
    web_name: str = ""


class _Event(pydantic.BaseModel):
    id: int
    average_entry_score: int
    finished: bool


class _Game(pydantic.BaseModel):
    """The two parts of bootstrap-static that only the command line reads."""

    events: list[_Event]
    total_players: int


class _Chip(pydantic.BaseModel):
    """A chip of bootstrap-static that the planner plays."""

    name: Kind
    start_event: int  # the first gameweek it can be played in
    stop_event: int  # the last


class _OtherChip(pydantic.BaseModel):
    """A chip of bootstrap-static that the planner does not play: "manager"."""

    name: str


class _Season(pydantic.BaseModel):
    """The chips of bootstrap-static: no list before 2024-25 GW16."""

    # the smart union takes _Chip for a name of Kind, _OtherChip for another
    chips: list[_Chip | _OtherChip] = []


class _Row(pydantic.BaseModel):
    total: int


class _Results(pydantic.BaseModel):
    results: list[_Row]


class _Standings(pydantic.BaseModel):
    """A page of a classic league's standings."""

    standings: _Results


_FIXTURES = pydantic.TypeAdapter(list[UpcomingGame])
_TEAMS = pydantic.TypeAdapter(list[Team])
_GAMES = pydantic.TypeAdapter(list[_GameRow])
_PLAYERS = pydantic.TypeAdapter(list[_PlayerRow])


def _request(url: str, headers: dict[str, str] | None) -> requests.Response:
    response = requests.get(
        url, headers=headers, timeout=TIMEOUT, allow_redirects=headers is None
    )
    status = response.status_code
    if (
        status == http.HTTPStatus.TOO_MANY_REQUESTS
        or status >= http.HTTPStatus.INTERNAL_SERVER_ERROR
    ):
        response.raise_for_status()
    return response


def get(url: str, headers: dict[str, str] | None = None) -> requests.Response:
    # A followed redirect would carry the headers (a login token) to wherever it points.
    for attempt in range(1, TRIES):
        try:
            response = _request(url, headers)
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
            time.sleep(attempt)
        else:
            return _checked(response, url)
    return _checked(_request(url, headers), url)


def _checked(response: requests.Response, url: str) -> requests.Response:
    response.raise_for_status()
    if response.is_redirect:
        msg = f"Not following the redirect from {url}."
        raise RuntimeError(msg)
    return response


def _csv[T](url: str, rows: pydantic.TypeAdapter[list[T]]) -> list[T]:
    return rows.validate_python(csv.DictReader(io.StringIO(get(url).text)))


def _stat[T](cell: _Stat[T]) -> T | None:
    return None if cell == "" else cell


def _historic_game(row: _GameRow, position: POSITIONS) -> HistoricGame:
    return HistoricGame(
        element=row.element,
        GW=row.GW,
        kickoff_time=row.kickoff_time,
        minutes=row.minutes,
        opponent_team=row.opponent_team,
        position=position,
        selected=row.selected,
        team=row.team,
        total_points=row.total_points,
        was_home=row.was_home,
        fixture=_stat(row.fixture),
        goals_scored=_stat(row.goals_scored),
        assists=_stat(row.assists),
        clean_sheets=_stat(row.clean_sheets),
        goals_conceded=_stat(row.goals_conceded),
        saves=_stat(row.saves),
        bonus=_stat(row.bonus),
        starts=_stat(row.starts),
        expected_goals=_stat(row.expected_goals),
        expected_assists=_stat(row.expected_assists),
        defensive_contribution=_stat(row.defensive_contribution),
        value=_stat(row.value),
        team_h_score=_stat(row.team_h_score),
        team_a_score=_stat(row.team_a_score),
    )


class FplApi:
    def bootstrap(self) -> Bootstrap:
        return Bootstrap.model_validate_json(get(f"{API}/bootstrap-static/").content)

    def averages(self) -> dict[int, int]:
        """Gameweek -> the average manager's score, for every finished gameweek:
        average_entry_score of the events of bootstrap-static with finished set."""
        game = _Game.model_validate_json(get(f"{API}/bootstrap-static/").content)
        return {e.id: e.average_entry_score for e in game.events if e.finished}

    def chips(self) -> list[tuple[Kind, int, int]]:
        """The season's chips the planner plays, in the order of the `chips`
        list of bootstrap-static: name, start_event and stop_event, the first
        and the last gameweek each can be played in. A chip of another name is
        left out; a response without the list gives none."""
        season = _Season.model_validate_json(get(f"{API}/bootstrap-static/").content)
        return [
            (c.name, c.start_event, c.stop_event)
            for c in season.chips
            if isinstance(c, _Chip)
        ]

    def line(self, share: float = 0.01) -> int:
        """The total points of the manager on the overall rank
        ceil(share x total_players of bootstrap-static): the top-1% line.

        One page of the overall league's standings holds 50 ranks:
        leagues-classic/314/standings/?page_standings=<page>, pages from 1; the
        points are `total` of the row at that rank's place in
        standings.results. Raises RuntimeError when the page has no such row.
        """
        game = _Game.model_validate_json(get(f"{API}/bootstrap-static/").content)
        page, place = divmod(math.ceil(share * game.total_players) - 1, PAGE)
        url = f"{API}/leagues-classic/{OVERALL}/standings/?page_standings={page + 1}"
        rows = _Standings.model_validate_json(get(url).content).standings.results
        if place >= len(rows):
            msg = f"No row {place + 1} on {url}."
            raise RuntimeError(msg)
        return rows[place].total

    def element_summary(self, element_id: int) -> Summary:
        url = f"{API}/element-summary/{element_id}/"
        return Summary.model_validate_json(get(url).content)

    def fixtures(self) -> list[UpcomingGame]:
        return _FIXTURES.validate_json(get(f"{API}/fixtures/").content)

    def historic_teams(self, session: str) -> list[Team]:
        return _csv(f"{HISTORY}/{session}/teams.csv", _TEAMS)

    def historic_games(self, session: str) -> list[HistoricGame]:
        rows = _csv(f"{HISTORY}/{session}/gws/merged_gw.csv", _GAMES)
        return [
            _historic_game(row, "GKP" if row.position == "GK" else row.position)
            for row in rows
            if row.position != "AM"
        ]

    def historic_players(self, session: str) -> list[Person]:
        return [
            Person(
                code=p.code,
                first_name=p.first_name,
                id=p.id,
                news="",
                second_name=p.second_name,
                web_name=p.web_name,
            )
            for p in _csv(f"{HISTORY}/{session}/players_raw.csv", _PLAYERS)
        ]
