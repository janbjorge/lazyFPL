"""FplSource port over HTTP: the official FPL API and vaastav's history CSVs."""

from __future__ import annotations

import csv
import http
import io
import time

import requests

API = "https://fantasy.premierleague.com/api"
HISTORY = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
TIMEOUT = 30
TRIES = 3


def get(url: str, headers: dict[str, str] | None = None) -> requests.Response:
    # A followed redirect would carry the headers (a login token) to wherever it points.
    for attempt in range(1, TRIES + 1):
        try:
            response = requests.get(
                url, headers=headers, timeout=TIMEOUT, allow_redirects=headers is None
            )
            status = response.status_code
            if status != http.HTTPStatus.TOO_MANY_REQUESTS and status < 500:  # noqa: PLR2004
                break
            response.raise_for_status()
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
            if attempt == TRIES:
                raise
            time.sleep(attempt)
    response.raise_for_status()
    if response.is_redirect:
        raise RuntimeError(f"Not following the redirect from {url}.")
    return response


def _csv(url: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(get(url).text)))


class FplApi:
    def bootstrap(self) -> dict:
        return get(f"{API}/bootstrap-static/").json()

    def element_summary(self, element_id: int) -> dict:
        return get(f"{API}/element-summary/{element_id}/").json()

    def fixtures(self) -> list[dict]:
        return get(f"{API}/fixtures/").json()

    def historic_teams(self, session: str) -> list[dict]:
        return _csv(f"{HISTORY}/{session}/teams.csv")

    def historic_games(self, session: str) -> list[dict]:
        return _csv(f"{HISTORY}/{session}/gws/merged_gw.csv")

    def historic_players(self, session: str) -> list[dict]:
        return _csv(f"{HISTORY}/{session}/players_raw.csv")
