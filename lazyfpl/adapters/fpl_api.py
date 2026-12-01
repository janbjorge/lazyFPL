"""FplSource port over HTTP: the official FPL API and vaastav's history CSVs."""

from __future__ import annotations

import csv
import io

import requests

API = "https://fantasy.premierleague.com/api"
HISTORY = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
TIMEOUT = 30


def _get(url: str) -> requests.Response:
    response = requests.get(url, timeout=TIMEOUT)
    response.raise_for_status()
    return response


def _csv(url: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(_get(url).text)))


class FplApi:
    def bootstrap(self) -> dict:
        return _get(f"{API}/bootstrap-static/").json()

    def element_fixtures(self, element_id: int) -> list[dict]:
        return _get(f"{API}/element-summary/{element_id}/").json()["fixtures"]

    def historic_teams(self, session: str) -> list[dict]:
        return _csv(f"{HISTORY}/{session}/teams.csv")

    def historic_games(self, session: str) -> list[dict]:
        return _csv(f"{HISTORY}/{session}/gws/merged_gw.csv")

    def historic_players(self, session: str) -> list[dict]:
        return _csv(f"{HISTORY}/{session}/players_raw.csv")
