"""Populate use case: rebuild the snapshot from vaastav's history and the FPL API."""

from __future__ import annotations

import collections
import concurrent.futures
import datetime as dt
from typing import get_args

import pydantic

from lazyfpl.application.ports import FplSource, Repository, Track, untracked
from lazyfpl.domain.models import CURRENT_SESSION, POSITIONS, SESSIONS, Game, MatchStats

# vaastav writes goalkeepers as "GK"; anything else (e.g. assistant managers) is
# not a player.
HISTORIC_POSITIONS = {"GK", *get_args(POSITIONS)}
# Stats that start mid-history: vaastav zero-fills gameweeks before (2022-23 GW1-15).
LATE_STATS = (
    "starts",
    "expected_goals",
    "expected_assists",
    "defensive_contribution",
)


class LiveGame(MatchStats):
    """A played game in the FPL API's element-summary history, in Game's names."""

    gw: int = pydantic.Field(alias="round")
    is_home: bool = pydantic.Field(alias="was_home")
    kickoff: dt.datetime = pydantic.Field(alias="kickoff_time")
    minutes: int
    opponent_team: int
    points: int = pydantic.Field(alias="total_points")
    selected: int

    # A season that lacks a stat leaves it blank: None, as Game keeps it.
    @pydantic.field_validator(*MatchStats.model_fields, mode="before")
    @classmethod
    def blank_to_none(cls, value: object) -> object:
        return None if value == "" else value


class HistoricGame(LiveGame):
    element: int
    gw: int = pydantic.Field(alias="GW")
    position: POSITIONS
    team: str

    @pydantic.field_validator("position", mode="before")
    @classmethod
    def gk_to_gkp(cls, value: str) -> str:
        return "GKP" if value == "GK" else value


class Team(pydantic.BaseModel):
    code: int
    id: int
    name: str
    short_name: str


class UpcomingGame(pydantic.BaseModel):
    fixture: int | None = pydantic.Field(default=None, alias="id")
    gw: int | None = pydantic.Field(alias="event")
    kickoff_time: dt.datetime | None = pydantic.Field(default=None)
    team_a: int
    team_h: int
    finished: bool = False  # only the fixtures endpoint says


class Person(pydantic.BaseModel):
    """The element fields a Game copies; a historic player has no more."""

    code: int
    first_name: str
    id: int
    news: str
    second_name: str
    web_name: str


class Element(Person):
    element_type: int
    now_cost: int
    team: int


class Event(pydantic.BaseModel):
    id: int
    deadline_time: str


class ElementType(pydantic.BaseModel):
    id: int
    singular_name_short: str


class Bootstrap(pydantic.BaseModel):
    element_types: list[ElementType]
    elements: list[Element]
    events: list[Event]
    teams: list[Team]


class Summary(pydantic.BaseModel):
    fixtures: list[UpcomingGame]
    history: list[LiveGame]


def full_name(element: Person) -> str:
    return f"{element.first_name} {element.second_name}"


def blank_zero_filled(played: list[Game]) -> None:
    """A late stat that is 0 for every game with minutes in a gameweek is missing
    there, not 0: blanks it on every game of that gameweek."""
    weeks = collections.defaultdict[tuple[str, int], list[Game]](list)
    for g in played:
        weeks[g.session, g.gw].append(g)
    for week in weeks.values():
        for stat in LATE_STATS:
            known = [
                getattr(g, stat)
                for g in week
                if g.minutes is not None
                and g.minutes > 0
                and getattr(g, stat) is not None
            ]
            if known and not any(known):
                for g in week:
                    setattr(g, stat, None)


def populate(
    source: FplSource,
    repo: Repository,
    track: Track = untracked,
) -> None:
    """Fetches everything first, then swaps the snapshot: a failed download
    leaves the previous data in place."""
    bootstrap = Bootstrap.model_validate(source.bootstrap())
    if (year := bootstrap.events[0].deadline_time[:4]) != CURRENT_SESSION[:4]:
        msg = (
            f"FPL is in {year}, lazyfpl knows up to {CURRENT_SESSION}:"
            " add the season to SESSIONS in lazyfpl/domain/models.py."
        )
        raise RuntimeError(msg)
    kinds = {t.id: t.singular_name_short for t in bootstrap.element_types}
    elements = {
        e.id: e
        for e in bootstrap.elements
        if kinds[e.element_type] in get_args(POSITIONS)
    }

    # vaastav lags weeks behind: this season comes from the live API only.
    past = [str(s) for s in get_args(SESSIONS) if s != CURRENT_SESSION]
    teams = {
        session: [Team.model_validate(t) for t in source.historic_teams(session)]
        for session in past
    }
    teams[CURRENT_SESSION] = bootstrap.teams
    by_name = {(s, t.name): t for s, ts in teams.items() for t in ts}
    by_id = {(s, t.id): t for s, ts in teams.items() for t in ts}

    def game(
        element: Person,
        session: str,
        team: Team,
        opponent: Team,
        **fields: object,
    ) -> Game:
        return Game.model_validate(
            {
                "news": element.news,
                "opponent": opponent.name,
                "opponent_code": opponent.code,
                "opponent_short": opponent.short_name,
                "player_id": element.id,
                "player_code": element.code,
                "player": full_name(element),
                "session": session,
                "team": team.name,
                "team_code": team.code,
                "team_short": team.short_name,
                "webname": element.web_name,
                **fields,
            }
        )

    # Played games by (player code, season, fixture): vaastav's 2025-26 merged_gw
    # repeats some rows verbatim, and the first one is kept.
    played = dict[tuple[int, str, int], Game]()
    # Element ids change every season and names are not unique; codes are both.
    live = {e.code: e for e in elements.values()}
    for session in past:
        # This season's element id to the live element, else to the player as he
        # was then: the model trains on players who have left the game too.
        players = {
            int(str(p["id"])): live.get(int(str(p["code"])))
            or Person(
                code=int(str(p["code"])),
                first_name=str(p.get("first_name", "")),
                id=int(str(p["id"])),
                news="",
                second_name=str(p.get("second_name", "")),
                web_name=str(p.get("web_name", "")),
            )
            for p in source.historic_players(session)
        }
        rows = source.historic_games(session)
        for row in track(rows, f"Populate games: {session}", len(rows)):
            if row.get("position") not in HISTORIC_POSITIONS:
                continue
            historic = HistoricGame.model_validate(row)
            if (
                historic.fixture is None
                or historic.element not in players
                or (session, historic.team) not in by_name
                or (session, historic.opponent_team) not in by_id
                or (
                    key := (
                        players[historic.element].code,
                        session,
                        historic.fixture,
                    )
                )
                in played
            ):
                continue
            played[key] = game(
                players[historic.element],
                session,
                by_name[session, historic.team],
                by_id[session, historic.opponent_team],
                upcoming=False,
                **historic.model_dump(exclude={"element", "opponent_team", "team"}),
            )

    # Before the summaries: a match that finishes in between is then left out,
    # rather than kept with the partial history fetched before it finished.
    fixtures = {
        f.fixture: f
        for f in (UpcomingGame.model_validate(r) for r in source.fixtures())
    }
    with concurrent.futures.ThreadPoolExecutor() as pool:
        summaries = [
            Summary.model_validate(raw)
            for raw in track(
                pool.map(source.element_summary, elements),
                "Populate this season",
                len(elements),
            )
        ]

    for element, summary in zip(elements.values(), summaries, strict=False):
        listed = {f.fixture for f in summary.fixtures}
        for entry in summary.history:
            if entry.fixture is None or entry.fixture not in fixtures:
                continue
            fixture = fixtures[entry.fixture]
            if not fixture.finished:
                # A match in progress has partial minutes, points and score. It stays
                # to play, so its gameweek does not count as finished.
                if fixture.fixture not in listed:
                    summary.fixtures.append(fixture)
                continue
            if (key := (element.code, CURRENT_SESSION, entry.fixture)) in played:
                continue
            # The player may have moved since: his team then is the fixture's.
            team = fixture.team_h if entry.is_home else fixture.team_a
            played[key] = game(
                element,
                CURRENT_SESSION,
                by_id[CURRENT_SESSION, team],
                by_id[CURRENT_SESSION, entry.opponent_team],
                position=kinds[element.element_type],
                upcoming=False,
                **entry.model_dump(exclude={"opponent_team"}),
            )

    games = list(played.values())
    blank_zero_filled(games)

    deadlines = {e.id: e.deadline_time for e in bootstrap.events}
    for element, summary in zip(elements.values(), summaries, strict=False):
        team = element.team
        for upcoming in summary.fixtures:
            if upcoming.gw is None or upcoming.kickoff_time is None:
                continue  # Postponed.
            home = team == upcoming.team_h
            opponent = upcoming.team_a if home else upcoming.team_h
            games.append(
                game(
                    element,
                    CURRENT_SESSION,
                    by_id[CURRENT_SESSION, team],
                    by_id[CURRENT_SESSION, opponent],
                    deadline=deadlines.get(upcoming.gw),
                    fixture=upcoming.fixture,
                    gw=upcoming.gw,
                    is_home=home,
                    kickoff=upcoming.kickoff_time,
                    minutes=None,
                    points=None,
                    position=kinds[element.element_type],
                    selected=-1,
                    upcoming=True,
                )
            )

    repo.replace(
        games,
        {pid: e.now_cost for pid, e in elements.items()},
    )
