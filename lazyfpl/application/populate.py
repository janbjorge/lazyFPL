"""Populate use case: rebuild the snapshot from vaastav's history and the FPL API."""

from __future__ import annotations

import collections
import concurrent.futures
import datetime
from typing import get_args

import pydantic

from lazyfpl.application.ports import FplSource, Repository, Track, untracked
from lazyfpl.domain.models import CURRENT_SESSION, POSITIONS, SESSIONS, Game

# vaastav writes goalkeepers as "GK"; anything else (e.g. assistant managers) is
# not a player.
HISTORIC_POSITIONS = {"GK", *get_args(POSITIONS)}
# Stats that start mid-history: vaastav zero-fills gameweeks before (2022-23 GW1-15).
LATE_STATS = (
    "starts",
    "expected_goals",
    "expected_assists",
    "expected_goals_conceded",
    "defensive_contribution",
)


class HistoricGame(pydantic.BaseModel):
    element: int
    fixture: int
    gw: int = pydantic.Field(alias="GW")
    kickoff_time: datetime.datetime
    minutes: int
    opponent_team: int
    position: POSITIONS
    selected: int
    team: str
    total_points: int
    was_home: bool

    @pydantic.field_validator("position", mode="before")
    def gk_to_gkp(cls, value: str) -> str:
        return "GKP" if value == "GK" else value


class LiveGame(pydantic.BaseModel):
    """A played game in the FPL API's element-summary history."""

    fixture: int
    gw: int = pydantic.Field(alias="round")
    kickoff_time: datetime.datetime
    minutes: int
    opponent_team: int
    selected: int
    total_points: int
    was_home: bool


class Stats(pydantic.BaseModel):
    """The played-game fields Game keeps as they are: None where a season lacks them."""

    fixture: int | None = None
    goals_scored: int | None = None
    assists: int | None = None
    clean_sheets: int | None = None
    goals_conceded: int | None = None
    saves: int | None = None
    bonus: int | None = None
    bps: int | None = None
    starts: int | None = None
    expected_goals: float | None = None
    expected_assists: float | None = None
    expected_goals_conceded: float | None = None
    defensive_contribution: int | None = None
    value: int | None = None
    team_h_score: int | None = None
    team_a_score: int | None = None

    @pydantic.field_validator("*", mode="before")
    def blank_to_none(cls, value: object) -> object:
        return None if value == "" else value


class Team(pydantic.BaseModel):
    code: int
    id: int
    name: str
    short_name: str


class UpcomingGame(pydantic.BaseModel):
    fixture: int | None = pydantic.Field(default=None, alias="id")
    gw: int | None = pydantic.Field(alias="event")
    kickoff_time: datetime.datetime | None = pydantic.Field(default=None)
    team_a: int
    team_h: int


def full_name(element: dict) -> str:
    return f"{element['first_name']} {element['second_name']}"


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
                if g.minutes and getattr(g, stat) is not None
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

    # vaastav lags weeks behind: this season comes from the live API only.
    past = [s for s in get_args(SESSIONS) if s != CURRENT_SESSION]
    teams = {
        session: [Team.model_validate(t) for t in source.historic_teams(session)]
        for session in past
    }
    teams[CURRENT_SESSION] = [Team.model_validate(t) for t in bootstrap["teams"]]
    by_name = {(s, t.name): t for s, ts in teams.items() for t in ts}
    by_id = {(s, t.id): t for s, ts in teams.items() for t in ts}

    def game(
        element: dict,
        session: str,
        team: Team,
        opponent: Team,
        **fields: object,
    ) -> Game:
        return Game.model_validate(
            {
                "news": element["news"],
                "opponent": opponent.name,
                "opponent_code": opponent.code,
                "opponent_short": opponent.short_name,
                "player_id": element["id"],
                "player_code": element["code"],
                "player": full_name(element),
                "session": session,
                "team": team.name,
                "team_code": team.code,
                "team_short": team.short_name,
                "webname": element["web_name"],
                **fields,
            }
        )

    # Played games by (player code, season, fixture): vaastav's 2025-26 merged_gw
    # repeats some rows verbatim, and the first one is kept.
    played = dict[tuple[int, str, int], Game]()
    # Element ids change every season and names are not unique; codes are both.
    live = {e["code"]: e for e in elements.values()}
    for session in past:
        # This season's element id to the live element, else to the player as he
        # was then: the model trains on players who have left the game too.
        players = {
            int(p["id"]): live.get(int(p["code"]))
            or {
                "code": int(p["code"]),
                "first_name": p.get("first_name", ""),
                "id": int(p["id"]),
                "news": "",
                "second_name": p.get("second_name", ""),
                "web_name": p.get("web_name", ""),
            }
            for p in source.historic_players(session)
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
                or (
                    key := (
                        players[historic.element]["code"],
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
                gw=historic.gw,
                is_home=historic.was_home,
                kickoff=historic.kickoff_time,
                minutes=historic.minutes,
                points=historic.total_points,
                position=historic.position,
                selected=historic.selected,
                upcoming=False,
                **Stats.model_validate(row).model_dump(),
            )

    # Before the summaries: a match that finishes in between is then left out,
    # rather than kept with the partial history fetched before it finished.
    fixtures = {f["id"]: f for f in source.fixtures()}
    with concurrent.futures.ThreadPoolExecutor() as pool:
        summaries = list(
            track(
                pool.map(source.element_summary, elements),
                "Populate this season",
                len(elements),
            )
        )

    for element, summary in zip(elements.values(), summaries):
        listed = {f["id"] for f in summary["fixtures"]}
        for row in summary["history"]:
            entry = LiveGame.model_validate(row)
            if entry.fixture not in fixtures:
                continue
            fixture = fixtures[entry.fixture]
            if not fixture["finished"]:
                # A match in progress has partial minutes, points and score. It stays
                # to play, so its gameweek does not count as finished.
                if fixture["id"] not in listed:
                    summary["fixtures"].append(fixture)
                continue
            if (key := (element["code"], CURRENT_SESSION, entry.fixture)) in played:
                continue
            # The player may have moved since: his team then is the fixture's.
            team = fixture["team_h"] if entry.was_home else fixture["team_a"]
            played[key] = game(
                element,
                CURRENT_SESSION,
                by_id[CURRENT_SESSION, team],
                by_id[CURRENT_SESSION, entry.opponent_team],
                gw=entry.gw,
                is_home=entry.was_home,
                kickoff=entry.kickoff_time,
                minutes=entry.minutes,
                points=entry.total_points,
                position=kinds[element["element_type"]],
                selected=entry.selected,
                upcoming=False,
                **Stats.model_validate(row).model_dump(),
            )

    games = list(played.values())
    blank_zero_filled(games)

    deadlines = {e["id"]: e["deadline_time"] for e in bootstrap["events"]}
    for element, summary in zip(elements.values(), summaries):
        team = element["team"]
        for row in summary["fixtures"]:
            upcoming = UpcomingGame.model_validate(row)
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
                    position=kinds[element["element_type"]],
                    selected=-1,
                    upcoming=True,
                )
            )

    repo.replace(
        games,
        {pid: e["now_cost"] for pid, e in elements.items()},
    )
