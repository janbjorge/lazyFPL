"""TeamSource port over HTTP: a manager's squad on FPL.

FplPrivateTeam reads `/my-team/` with the manager's own login. Only that endpoint has
the transfers made since the last deadline, the bank, free transfers and selling
prices. FplPublicTeam needs no login but sees the squad as of the last deadline.
"""

from __future__ import annotations

import os
import pathlib
import time

import pydantic
import requests

from lazyfpl.adapters.fpl_api import API, TIMEOUT, _get
from lazyfpl.domain.ids import EntryId, PlayerId, Price
from lazyfpl.domain.models import CurrentTeam, Pick

# Premier League's PingOne OIDC server and the FPL web app's public client id.
TOKEN_URL = "https://account.premierleague.com/as/token"
CLIENT_ID = "bfcbaf69-aade-4c1b-8f00-c1cb8a193030"
EXPIRY_MARGIN = 60  # seconds: refresh the access token this long before it expires


class _Login(pydantic.BaseModel):
    """What is kept of the browser's `oidc.user:` entry; the rest (id token, a
    profile with name and email) is dropped."""

    refresh_token: str
    access_token: str = ""
    expires_at: float = 0.0  # epoch seconds


class _Token(pydantic.BaseModel):
    access_token: str
    expires_in: int
    refresh_token: str | None = None


class _MyPick(pydantic.BaseModel):
    element: int
    selling_price: int


class _Transfers(pydantic.BaseModel):
    bank: int
    limit: int | None  # free transfers this gameweek; None while a chip lifts it
    made: int


class _MyTeam(pydantic.BaseModel):
    picks: list[_MyPick]
    transfers: _Transfers


class _Entry(pydantic.BaseModel):
    current_event: int | None


class _EntryHistory(pydantic.BaseModel):
    bank: int


class _PublicPick(pydantic.BaseModel):
    element: int


class _PublicPicks(pydantic.BaseModel):
    entry_history: _EntryHistory
    picks: list[_PublicPick]


def save_login(path: pathlib.Path, browser_entry: str) -> None:
    """Saves the tokens from the browser's `oidc.user:` localStorage value."""
    _write(path, _Login.model_validate_json(browser_entry))


def _write(path: pathlib.Path, login: _Login) -> None:
    """Replaces `path` atomically. It holds a credential, so owner-only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.write(login.model_dump_json())
    tmp.replace(path)


class FplPrivateTeam:
    def __init__(self, login: pathlib.Path) -> None:
        self.login = login

    def _access_token(self) -> str:
        login = _Login.model_validate_json(self.login.read_text())
        if login.access_token and login.expires_at - EXPIRY_MARGIN > time.time():
            return login.access_token
        response = requests.post(
            TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "refresh_token": login.refresh_token,
                "client_id": CLIENT_ID,
            },
            timeout=TIMEOUT,
            allow_redirects=False,
        )
        # invalid_grant: the refresh token expired, was revoked or was already used.
        if response.status_code == requests.codes.bad_request:
            raise RuntimeError("FPL login expired: run `fpl login` again.")
        response.raise_for_status()
        token = _Token.model_validate_json(response.text)
        # Refresh tokens are single-use: save the rotated one before anything else.
        _write(
            self.login,
            _Login(
                refresh_token=token.refresh_token or login.refresh_token,
                access_token=token.access_token,
                expires_at=time.time() + token.expires_in,
            ),
        )
        return token.access_token

    def current_team(self, entry: EntryId) -> CurrentTeam:
        response = requests.get(
            f"{API}/my-team/{entry}/",
            headers={"X-API-Authorization": f"Bearer {self._access_token()}"},
            timeout=TIMEOUT,
            # A followed redirect would carry the token header to wherever it points.
            allow_redirects=False,
        )
        response.raise_for_status()
        if response.is_redirect:
            raise RuntimeError(f"FPL redirected /my-team/{entry}/; not following.")
        team = _MyTeam.model_validate_json(response.text)
        limit, made = team.transfers.limit, team.transfers.made
        return CurrentTeam(
            entry=entry,
            picks=tuple(
                Pick(PlayerId(p.element), Price(p.selling_price)) for p in team.picks
            ),
            bank=Price(team.transfers.bank),
            free_transfers=None if limit is None else max(limit - made, 0),
            pending_included=True,
        )


class FplPublicTeam:
    def current_team(self, entry: EntryId) -> CurrentTeam:
        entry_page = _Entry.model_validate_json(_get(f"{API}/entry/{entry}/").text)
        gw = entry_page.current_event
        if gw is None:
            raise RuntimeError(f"Team {entry} has no picks yet this season.")
        picks = _PublicPicks.model_validate_json(
            _get(f"{API}/entry/{entry}/event/{gw}/picks/").text
        )
        return CurrentTeam(
            entry=entry,
            picks=tuple(Pick(PlayerId(p.element), None) for p in picks.picks),
            bank=Price(picks.entry_history.bank),
            free_transfers=None,
            pending_included=False,
        )
