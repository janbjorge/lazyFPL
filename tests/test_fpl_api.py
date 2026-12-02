from __future__ import annotations

import time

import pytest
import requests

from lazyfpl.adapters import fpl_api


class Reply:
    def __init__(self, status: int, is_redirect: bool = False) -> None:
        self.status_code, self.is_redirect = status, is_redirect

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


def test_get_retries_a_503(monkeypatch: pytest.MonkeyPatch) -> None:
    ok = Reply(200)
    calls = fake_get(monkeypatch, Reply(503), ok)
    assert fpl_api.get("u") is ok  # type: ignore[comparison-overlap]
    assert len(calls) == 2


def test_get_retries_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    ok = Reply(200)
    fake_get(monkeypatch, requests.Timeout(), ok)
    assert fpl_api.get("u") is ok  # type: ignore[comparison-overlap]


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
