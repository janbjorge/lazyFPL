"""Populate use case: rebuild the snapshot from vaastav's history and the FPL API."""

from __future__ import annotations

import collections
import concurrent.futures
from typing import TYPE_CHECKING, get_args

from lazyfpl.application.ports import Track, untracked
from lazyfpl.domain.models import CURRENT_SESSION, POSITIONS, SESSIONS, Game

if TYPE_CHECKING:
    from lazyfpl.application.ports import (
        Element,
        FplSource,
        Person,
        Repository,
        Team,
    )

# Stats that start mid-history: vaastav zero-fills gameweeks before (2022-23 GW1-15).
LATE_STATS = (
    "starts",
    "expected_goals",
    "expected_assists",
    "defensive_contribution",
)

# The chance of playing when FPL's percent is null, by status (as STATUS_COP in
# research/scratch/reeval.py): available, doubtful; any other status 0.
STATUS_CHANCE = {"a": 1.0, "d": 0.5}


def full_name(element: Person) -> str:
    return f"{element.first_name} {element.second_name}"


def chance(element: Element) -> float:
    """FPL's chance, 0 to 1, that the element plays in the next gameweek."""
    if element.chance_of_playing_next_round is None:
        return STATUS_CHANCE.get(element.status, 0.0)
    return element.chance_of_playing_next_round / 100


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
    bootstrap = source.bootstrap()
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
    teams = {session: source.historic_teams(session) for session in past}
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
            p.id: live.get(p.code) or p for p in source.historic_players(session)
        }
        rows = source.historic_games(session)
        for historic in track(rows, f"Populate games: {session}", len(rows)):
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
    fixtures = {f.fixture: f for f in source.fixtures()}
    with concurrent.futures.ThreadPoolExecutor() as pool:
        summaries = list(
            track(
                pool.map(source.element_summary, elements),
                "Populate this season",
                len(elements),
            )
        )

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
                    chance=chance(element),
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
