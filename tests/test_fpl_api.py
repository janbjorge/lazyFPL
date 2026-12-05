from __future__ import annotations

import csv
import datetime as dt
import io
import json
import time

import pydantic
import pytest
import requests

from lazyfpl.adapters import fpl_api
from lazyfpl.application.ports import Person

SESSION = "2020-21"
# A merged_gw.csv row: cells are text, expected_goals is blank, starts is no column.
KEEPER = {
    "element": "1",
    "expected_goals": "",
    "fixture": "1",
    "GW": "1",
    "kickoff_time": "2020-09-12T11:30:00Z",
    "minutes": "90",
    "name": "B. Leno",
    "opponent_team": "12",
    "position": "GK",
    "selected": "5000",
    "team": "Arsenal",
    "total_points": "9",
    "was_home": "True",
    "xP": "5.0",
}
TEAM = {
    "code": "3",
    "id": "11",
    "name": "Arsenal",
    "pulse_id": "1",
    "short_name": "ARS",
}
# element-summary, in the FPL API's names.
PLAYED = {
    "fixture": 1,
    "ict_index": "9.0",
    "kickoff_time": "2025-08-16T11:30:00Z",
    "minutes": 90,
    "opponent_team": 2,
    "round": 3,
    "selected": 5000,
    "total_points": 12,
    "was_home": True,
}
UPCOMING = {"difficulty": 3, "event": 20, "id": 201, "team_a": 1, "team_h": 2}


class Reply:
    def __init__(self, status: int, is_redirect: bool = False, text: str = "") -> None:
        self.status_code, self.is_redirect = status, is_redirect
        self.text, self.content = text, text.encode()

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(self.status_code)


def fake_get(
    monkeypatch: pytest.MonkeyPatch, *outcomes: Reply | Exception
) -> list[int]:
    calls: list[int] = []
    queue = list(outcomes)

    def get(*args: object, **kwargs: object) -> Reply:
        calls.append(1)
        outcome = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(fpl_api.requests, "get", get)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return calls


def json_reply(body: object) -> Reply:
    return Reply(200, text=json.dumps(body))


def csv_reply(*rows: dict[str, str]) -> Reply:
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return Reply(200, text=out.getvalue())


def without[V](row: dict[str, V], *unread: str) -> dict[str, V]:
    return {k: v for k, v in row.items() if k not in unread}


def test_get_retries_a_503(monkeypatch: pytest.MonkeyPatch) -> None:
    ok = Reply(200)
    calls = fake_get(monkeypatch, Reply(503), ok)
    assert fpl_api.get("u") is ok
    assert len(calls) == 2


def test_get_retries_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    ok = Reply(200)
    fake_get(monkeypatch, requests.Timeout(), ok)
    assert fpl_api.get("u") is ok


def test_get_gives_up_after_three_tries(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_get(monkeypatch, Reply(503))
    with pytest.raises(requests.HTTPError):
        fpl_api.get("u")
    assert len(calls) == 3


def test_get_does_not_retry_a_404(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_get(monkeypatch, Reply(404))
    with pytest.raises(requests.HTTPError):
        fpl_api.get("u")
    assert len(calls) == 1


def test_get_refuses_a_redirect_with_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_get(monkeypatch, Reply(302, is_redirect=True))
    with pytest.raises(RuntimeError):
        fpl_api.get("u", headers={"X-Api-Authorization": "t"})


def test_bootstrap_rejects_an_element_without_a_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    element = {"code": 223340, "element_type": 3, "first_name": "Bukayo", "id": 7}
    element |= {"news": "", "second_name": "Saka", "team": 1, "web_name": "Saka"}
    body = {"element_types": [], "elements": [element], "events": [], "teams": []}
    fake_get(monkeypatch, json_reply(body))
    with pytest.raises(pydantic.ValidationError, match="now_cost"):
        fpl_api.FplApi().bootstrap()


def test_element_summary_reads_the_api_names(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_get(monkeypatch, json_reply({"fixtures": [UPCOMING], "history": [PLAYED]}))
    summary = fpl_api.FplApi().element_summary(7)
    [played] = summary.history
    kickoff = dt.datetime(2025, 8, 16, 11, 30, tzinfo=dt.UTC)
    assert (played.gw, played.is_home, played.kickoff, played.points) == (
        3,
        True,
        kickoff,
        12,
    )
    assert [(f.fixture, f.gw) for f in summary.fixtures] == [(201, 20)]


def test_historic_games_reads_vaastavs_text(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_get(
        monkeypatch, csv_reply(KEEPER, KEEPER | {"element": "8", "position": "AM"})
    )
    [keeper] = fpl_api.FplApi().historic_games(SESSION)  # assistant managers go
    assert (keeper.element, keeper.gw, keeper.minutes, keeper.is_home) == (
        1,
        1,
        90,
        True,
    )
    assert (keeper.position, keeper.expected_goals, keeper.starts) == (
        "GKP",
        None,
        None,
    )


def test_historic_games_rejects_text_for_a_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_get(monkeypatch, csv_reply(KEEPER | {"minutes": "90+"}))
    with pytest.raises(pydantic.ValidationError, match="minutes"):
        fpl_api.FplApi().historic_games(SESSION)


def test_historic_players_without_names(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_get(monkeypatch, csv_reply({"id": "1", "code": "223340"}))
    assert fpl_api.FplApi().historic_players(SESSION) == [
        Person(code=223340, first_name="", id=1, news="", second_name="", web_name="")
    ]


def test_ignores_columns_it_does_not_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """A vaastav or FPL change in a column lazyfpl never reads must not break it."""
    trimmed = {
        "fixtures": [without(UPCOMING, "difficulty")],
        "history": [without(PLAYED, "ict_index")],
    }
    fake_get(
        monkeypatch,
        csv_reply(KEEPER),
        csv_reply(without(KEEPER, "name", "xP")),
        csv_reply(TEAM),
        csv_reply(without(TEAM, "pulse_id")),
        json_reply({"fixtures": [UPCOMING], "history": [PLAYED]}),
        json_reply(trimmed),
    )
    api = fpl_api.FplApi()
    assert api.historic_games(SESSION) == api.historic_games(SESSION)
    assert api.historic_teams(SESSION) == api.historic_teams(SESSION)
    assert api.element_summary(7) == api.element_summary(7)


def test_averages_reads_the_finished_gameweeks(monkeypatch: pytest.MonkeyPatch) -> None:
    events = [
        {"id": 1, "average_entry_score": 57, "finished": True, "name": "Gameweek 1"},
        {"id": 2, "average_entry_score": 64, "finished": True, "name": "Gameweek 2"},
        {"id": 3, "average_entry_score": 0, "finished": False, "name": "Gameweek 3"},
    ]
    fake_get(monkeypatch, json_reply({"events": events, "total_players": 10_000}))
    assert fpl_api.FplApi().averages() == {1: 57, 2: 64}


def test_chips_reads_the_names_and_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    chips = [
        {"id": 1, "name": "wildcard", "start_event": 2, "stop_event": 19},
        {"id": 2, "name": "3xc", "start_event": 1, "stop_event": 19},
        {"id": 6, "name": "manager", "start_event": 24, "stop_event": 38},
        {"id": 8, "name": "3xc", "start_event": 20, "stop_event": 38},
    ]
    fake_get(monkeypatch, json_reply({"chips": chips, "total_players": 10_000}))
    assert fpl_api.FplApi().chips() == [
        ("wildcard", 2, 19),
        ("3xc", 1, 19),
        ("3xc", 20, 38),
    ]
    fake_get(monkeypatch, json_reply({"events": [], "total_players": 10_000}))
    assert fpl_api.FplApi().chips() == []


def standings(page: int, rows: int = 50) -> Reply:
    """A page of the overall league: rank r has 3000 - r points."""
    first = 50 * (page - 1) + 1
    results = [
        {"entry": 9000 + rank, "rank": rank, "rank_sort": rank, "total": 3000 - rank}
        for rank in range(first, first + rows)
    ]
    body = {"standings": {"has_next": True, "page": page, "results": results}}
    return json_reply(body | {"league": {"id": 314}})


@pytest.mark.parametrize(
    ("managers", "share", "rank", "page"),
    [(10_000, 0.01, 100, 2), (10_001, 0.01, 101, 3), (10_000, 0.05, 500, 10)],
)
def test_line_reads_the_points_on_the_rank(
    monkeypatch: pytest.MonkeyPatch, managers: int, share: float, rank: int, page: int
) -> None:
    urls: list[str] = []

    def get(url: str, **kwargs: object) -> Reply:
        urls.append(url)
        if "bootstrap-static" in url:
            return json_reply({"events": [], "total_players": managers})
        return standings(page)

    monkeypatch.setattr(fpl_api.requests, "get", get)
    assert fpl_api.FplApi().line(share) == 3000 - rank
    assert urls[-1].endswith(f"/leagues-classic/314/standings/?page_standings={page}")


def test_line_needs_the_rank_on_its_page(monkeypatch: pytest.MonkeyPatch) -> None:
    def get(url: str, **kwargs: object) -> Reply:
        if "bootstrap-static" in url:
            return json_reply({"events": [], "total_players": 10_000})
        return standings(2, rows=10)  # ranks 51 to 60 only

    monkeypatch.setattr(fpl_api.requests, "get", get)
    with pytest.raises(RuntimeError):
        fpl_api.FplApi().line()
