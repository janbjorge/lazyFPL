"""FplSource port over HTTP: the official FPL API and vaastav's history CSVs."""

from __future__ import annotations

import csv
import http
import io
import time

import pydantic
import requests

from lazyfpl.application.ports import Row

API = "https://fantasy.premierleague.com/api"
HISTORY = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
TIMEOUT = 30
TRIES = 3
ROW = pydantic.TypeAdapter(Row)
ROWS = pydantic.TypeAdapter(list[Row])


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


def _csv(url: str) -> list[dict[str, str]]:
    return [
        {k: v for k, v in row.items() if isinstance(v, str)}
        for row in csv.DictReader(io.StringIO(get(url).text))
    ]


class FplApi:
    def bootstrap(self) -> Row:
        return ROW.validate_json(get(f"{API}/bootstrap-static/").content)

    def element_summary(self, element_id: int) -> Row:
        return ROW.validate_json(get(f"{API}/element-summary/{element_id}/").content)

    def fixtures(self) -> list[Row]:
        return ROWS.validate_json(get(f"{API}/fixtures/").content)

    def historic_teams(self, session: str) -> list[dict[str, str]]:
        return _csv(f"{HISTORY}/{session}/teams.csv")

    def historic_games(self, session: str) -> list[dict[str, str]]:
        return _csv(f"{HISTORY}/{session}/gws/merged_gw.csv")

    def historic_players(self, session: str) -> list[dict[str, str]]:
        return _csv(f"{HISTORY}/{session}/players_raw.csv")
