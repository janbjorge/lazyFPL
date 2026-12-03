from __future__ import annotations

import json
import sys
import time
from typing import TYPE_CHECKING

import pytest
import requests

from lazyfpl.adapters import fpl_team
from lazyfpl.domain.ids import EntryId, PlayerId, Price
from lazyfpl.domain.models import CurrentTeam, Pick

if TYPE_CHECKING:
    import pathlib

MY_TEAM = {
    "picks": [
        {"element": 7, "selling_price": 101},
        {"element": 9, "selling_price": 45},
    ],
    "transfers": {"bank": 12, "limit": 2, "made": 1},
}


class Reply:
    def __init__(self, status: int, body: object) -> None:
        self.status_code, self.text, self.is_redirect = status, json.dumps(body), False

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(self.status_code)


def logged_in(tmp_path: pathlib.Path, expires_at: float) -> pathlib.Path:
    path = tmp_path / "login.json"
    browser_entry = {
        "refresh_token": "r1",
        "access_token": "a1",
        "expires_at": expires_at,
        "id_token": "id",
        "profile": {"email": "me@example.com"},
    }
    fpl_team.save_login(path, json.dumps(browser_entry))
    return path


def test_login_keeps_only_the_tokens_owner_only(tmp_path: pathlib.Path) -> None:
    path = logged_in(tmp_path, expires_at=0)
    # Windows has no POSIX modes; the user profile's folder permissions guard it.
    if sys.platform != "win32":
        assert path.stat().st_mode & 0o777 == 0o600
    assert set(json.loads(path.read_text())) == {
        "refresh_token",
        "access_token",
        "expires_at",
    }


def test_private_team_reuses_a_fresh_token(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = logged_in(tmp_path, expires_at=time.time() + 3600)
    seen: dict[str, object] = {}

    def get(url: str, **kwargs: object) -> Reply:
        seen.update(kwargs, url=url)
        return Reply(200, MY_TEAM)

    def post(*args: object, **kwargs: object) -> Reply:
        msg = "refreshed a fresh token"
        raise AssertionError(msg)

    monkeypatch.setattr(fpl_team.requests, "get", get)
    monkeypatch.setattr(fpl_team.requests, "post", post)

    assert fpl_team.FplPrivateTeam(path).current_team(EntryId(5)) == CurrentTeam(
        picks=(Pick(PlayerId(7), Price(101)), Pick(PlayerId(9), Price(45))),
        bank=Price(12),
        free_transfers=1,
        pending_included=True,
    )
    assert seen["url"] == f"{fpl_team.API}/my-team/5/"
    assert seen["headers"] == {"X-API-Authorization": "Bearer a1"}
    assert seen["allow_redirects"] is False


def test_private_team_refreshes_and_saves_the_rotated_token(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = logged_in(tmp_path, expires_at=0)
    seen: dict[str, object] = {}

    def post(url: str, **kwargs: object) -> Reply:
        seen.update(token_url=url, token_data=kwargs["data"])
        return Reply(
            200, {"access_token": "a2", "refresh_token": "r2", "expires_in": 3600}
        )

    def get(url: str, **kwargs: object) -> Reply:
        seen.update(headers=kwargs["headers"])
        return Reply(200, MY_TEAM)

    monkeypatch.setattr(fpl_team.requests, "post", post)
    monkeypatch.setattr(fpl_team.requests, "get", get)

    fpl_team.FplPrivateTeam(path).current_team(EntryId(5))

    assert seen["token_url"] == fpl_team.TOKEN_URL
    assert seen["token_data"] == {
        "grant_type": "refresh_token",
        "refresh_token": "r1",
        "client_id": fpl_team.CLIENT_ID,
    }
    assert seen["headers"] == {"X-API-Authorization": "Bearer a2"}
    assert json.loads(path.read_text())["refresh_token"] == "r2"


def test_expired_login_says_to_log_in_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = logged_in(tmp_path, expires_at=0)

    def post(*args: object, **kwargs: object) -> Reply:
        return Reply(400, {"error": "invalid_grant"})

    monkeypatch.setattr(fpl_team.requests, "post", post)
    with pytest.raises(RuntimeError, match="fpl login") as error:
        fpl_team.FplPrivateTeam(path).current_team(EntryId(5))
    assert "r1" not in str(error.value)


def test_public_team_is_the_squad_at_the_last_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages = {
        "/entry/5/": {"current_event": 14},
        "/entry/5/event/14/picks/": {
            "entry_history": {"bank": 3},
            "picks": [{"element": 7}],
        },
    }

    def get(url: str, **kwargs: object) -> Reply:
        return Reply(200, pages[url.removeprefix(fpl_team.API)])

    monkeypatch.setattr(fpl_team.requests, "get", get)

    assert fpl_team.FplPublicTeam().current_team(EntryId(5)) == CurrentTeam(
        picks=(Pick(PlayerId(7), None),),
        bank=Price(3),
        free_transfers=None,
        pending_included=False,
    )
