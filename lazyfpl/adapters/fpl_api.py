"""FplSource port over HTTP: the official FPL API and vaastav's history CSVs."""

from __future__ import annotations

import csv
import io

import requests

API = "https://fantasy.premierleague.com/api"
HISTORY = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
TIMEOUT = 30


def _get(url: str, cookies: dict[str, str] | None = None) -> requests.Response:
    response = requests.get(url, cookies=cookies, timeout=TIMEOUT)
    response.raise_for_status()
    return response


def _csv(url: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(_get(url).text)))


class FplApi:
    def __init__(
        self, teamid: str = "", profile: str = "", sessionid: str = ""
    ) -> None:
        self.teamid, self.profile, self.sessionid = teamid, profile, sessionid

    def bootstrap(self) -> dict:
        return _get(f"{API}/bootstrap-static/").json()

    def element_fixtures(self, element_id: int) -> list[dict]:
        return _get(f"{API}/element-summary/{element_id}/").json()["fixtures"]

    def historic_teams(self, session: str) -> list[dict]:
        return _csv(f"{HISTORY}/{session}/teams.csv")

    def historic_games(self, session: str) -> list[dict]:
        return _csv(f"{HISTORY}/{session}/gws/merged_gw.csv")

    def picks(self) -> list[int]:
        """Element ids in the configured team."""
        if not self.teamid or not self.profile or not self.sessionid:
            raise RuntimeError(
                "Env. FPL-teamid and FPL-cookie/profile/sessionid must be set. "
                "FPL-team id from URL and cookie 'pl_profile' from 'application' "
                "in chrome."
            )
        response = _get(
            f"{API}/my-team/{self.teamid}/",
            cookies={"pl_profile": self.profile, "sessionid": self.sessionid},
        )
        return [p["element"] for p in response.json()["picks"]]
