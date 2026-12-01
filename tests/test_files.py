from __future__ import annotations

import pathlib

import pytest

from lazyfpl.adapters.files import FileRepository
from tests.factories import game


def test_snapshot_round_trip(tmp_path: pathlib.Path) -> None:
    games = [game(0), game(1, upcoming=True)]
    FileRepository(tmp_path).replace(games, {1: 100})

    fresh = FileRepository(tmp_path)
    assert fresh.games() == games
    assert fresh.prices() == {1: 100}


def test_replace_drops_models(tmp_path: pathlib.Path) -> None:
    repo = FileRepository(tmp_path)
    repo.replace([game(0)], {1: 100})
    repo.save_model(1, b"weights")
    assert repo.load_model(1) == b"weights"

    repo.replace([game(0)], {1: 100})
    assert repo.load_model(1) is None


def test_missing_snapshot_says_populate(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError, match="fpl populate"):
        FileRepository(tmp_path).games()
